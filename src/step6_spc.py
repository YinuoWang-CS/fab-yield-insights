"""第 6 步：控制图。

1. p 图：每周不良率有没有异常
2. I-MR 图：重点传感器有没有失控；失控时，产品的不良率是不是真的更高
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import config
from src.spc import imr_limits, p_chart, western_electric


def weekly_p_chart(table: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """每周不良率的 p 图，做两个版本，对比「基线怎么选」有多重要。

    版本 1：用全部 14 周的平均当中心线。缺点：7、8 月良率还在爬坡，把平均拉高了
    版本 2：用 9 月稳定期的平均当中心线，只监控稳定期之后的几周
    """
    week = table["tested_at"].dt.to_period("W").dt.start_time
    g = table.groupby(week)["is_fail"].agg(wafers="size", fails="sum").reset_index(names="week_start")

    # 版本 1：全部数据的平均
    p, center, low, high = p_chart(g["fails"], g["wafers"])
    g["fail_rate"], g["center_all"], g["ucl_all"] = p, center, high
    g["signal_all"] = np.where(p > high, "异常偏高", np.where(p < low, "异常偏低", "正常"))

    # 版本 2：稳定期的平均
    stable = table["tested_at"].between(config.STABLE_START, f"{config.STABLE_END} 23:59:59")
    p0 = float(table.loc[stable, "is_fail"].mean())
    _, _, low2, high2 = p_chart(g["fails"], g["wafers"], p_bar=p0)
    after = g["week_start"] > pd.Timestamp(config.STABLE_END)
    g["center_stable"] = np.where(after, p0, np.nan)
    g["ucl_stable"] = np.where(after, high2, np.nan)
    g["signal_stable"] = np.where(~after, "", np.where(p > high2, "异常偏高", "正常"))
    g["week_start"] = g["week_start"].dt.date
    return g, p0


def sensor_chart(table: pd.DataFrame, sensor: str) -> tuple[pd.DataFrame, dict]:
    """给一个传感器画 I-MR 图。控制限只用「前 30% 的合格品」来定，之后不再改。"""
    cut = int(len(table) * config.BASELINE_SHARE)
    baseline = table.iloc[:cut].loc[lambda d: d["is_fail"] == 0, sensor]
    lim = imr_limits(baseline)

    d = table[["wafer_id", "tested_at", "is_fail", sensor]].rename(columns={sensor: "value"}).dropna()
    d["sensor"] = sensor
    d["rule"] = western_electric(d["value"], lim)
    d["cl"], d["lcl"], d["ucl"] = lim.center, lim.lower, lim.upper
    d["phase"] = np.where(d["wafer_id"] <= cut, "建立基线", "监控")

    # 只看监控阶段：规则 1 报警的产品，不良率是不是更高？
    m = d[d["phase"] == "监控"]
    alarm = m["rule"] == 1
    a, b = int(m.loc[alarm, "is_fail"].sum()), int(alarm.sum())
    c, e = int(m.loc[~alarm, "is_fail"].sum()), int((~alarm).sum())
    p = fisher_exact([[a, b - a], [c, e - c]])[1] if b > 0 else np.nan
    info = {
        "sensor": sensor, "cl": lim.center, "lcl": lim.lower, "ucl": lim.upper,
        "monitored": len(m), "alarms": b, "alarm_rate": b / len(m),
        "fail_rate_alarm": a / b if b else np.nan, "fail_rate_normal": c / e if e else np.nan,
        "p_value": p,
        "any_rule_rate": float((m["rule"] > 0).mean()),
    }
    return d, info


def main() -> None:
    table = pd.read_parquet(config.PROCESSED / "wafers.parquet")

    week, stable_rate = weekly_p_chart(table)
    week.to_csv(config.OUTPUTS / "spc_weekly_p_chart.csv", index=False)
    print(week[["week_start", "wafers", "fails", "fail_rate", "ucl_all", "signal_all", "ucl_stable", "signal_stable"]]
          .round(4).to_string(index=False))

    key = pd.read_csv(config.OUTPUTS / "key_sensors.csv")
    chosen = key[key["evidence"].str.startswith(("A", "B"))]["sensor"].tolist()
    charts, infos = zip(*(sensor_chart(table, s) for s in chosen))
    pd.concat(charts).to_csv(config.OUTPUTS / "spc_sensor_points.csv", index=False)
    info = pd.DataFrame(infos)
    info.to_csv(config.OUTPUTS / "spc_sensor_summary.csv", index=False)
    print(info.round(4).to_string(index=False))
    (config.OUTPUTS / "spc_summary.json").write_text(json.dumps({
        "fail_rate_all": float(week["center_all"].iloc[0]),
        "fail_rate_stable": stable_rate,
        "alarm_weeks_all": week.loc[week["signal_all"] == "异常偏高", "week_start"].astype(str).tolist(),
        "alarm_weeks_stable": week.loc[week["signal_stable"] == "异常偏高", "week_start"].astype(str).tolist(),
        "sensor_rule1_alarms": int(info["alarms"].sum()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
