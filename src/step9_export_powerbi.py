"""第 9 步：导出给 Power BI 用的数据。

- data/*.csv          5 张表（星型模型）
- fab_yield.xlsx      同样的 5 张表，放在一个文件里，导入时只用选一次
- all_measures.dax    全部度量值，可以一次粘贴
- expected_answers.json  标准答案。在 Power BI 里做完以后拿来对数，数字一样才说明做对了
"""
import json

import numpy as np
import pandas as pd
from openpyxl.worksheet.table import Table

import config
from src.step3_build_db import shift_of


SHEETS = {"fact_wafer": "产品", "fact_sensor": "传感器读数", "dim_date": "日期", "dim_sensor": "传感器",
          "inspect_share": "检查比例"}


def write_workbook() -> None:
    """把 5 张表放进一个 Excel 文件。每张表都设成 Excel 的「表」，Power BI 能直接认出名字。"""
    with pd.ExcelWriter(config.ROOT / "powerbi" / "fab_yield.xlsx", engine="openpyxl") as out:
        for name, sheet in SHEETS.items():
            df = pd.read_csv(config.POWERBI / f"{name}.csv")
            for col in df.columns.intersection(["date", "week_start"]):
                df[col] = pd.to_datetime(df[col]).dt.date       # 真正的日期，不是文字
            if "tested_at" in df:
                df["tested_at"] = pd.to_datetime(df["tested_at"])
            df.to_excel(out, sheet_name=sheet, index=False)
            ws = out.sheets[sheet]
            ws.add_table(Table(displayName=name, ref=ws.dimensions))


def define_script(text: str) -> str:
    """把 measures.dax 变成一条 DAX 查询：先定义全部度量值，再算出几个数字用来对答案。"""
    lines, names = ["// 全部度量值。用法：粘贴到「DAX 查询」窗口 → 运行 → 对答案 → 点「用更改更新模型」", "DEFINE"], []
    for block in text.split("\n\n"):                            # 度量值之间用空行分开
        code = [x for x in block.splitlines() if x.strip() and not x.startswith("//")]
        if not code:
            continue
        name, first = code[0].split("=", 1)
        names.append(name.strip())
        lines += [f"    MEASURE fact_wafer[{names[-1]}] ={first.rstrip()}", *(f"        {x}" for x in code[1:]), ""]
    show = ",\n        ".join(f'"{n}", [{n}]' for n in names if n in CHECK)
    return "\n".join([*lines, "EVALUATE", "    ROW (", f"        {show}", "    )", ""])


# 没有任何筛选时应该得到的数字，用来检查度量值
CHECK = ("产品数", "不良数", "良率", "不良率 7 天", "稳定期不良率", "规则 1 报警数", "任意规则报警率", "选中的检查比例",
         "需检查数", "抓到的不良数", "抓到比例", "提升倍数", "总成本", "节省比例")


def build_fact_wafer(table: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    """产品事实表：一片一行，带上风险分和风险排名。"""
    fact = table[["wafer_id", "tested_at", "is_fail"]].copy()
    fact["date"] = fact["tested_at"].dt.date
    fact["shift"] = fact["tested_at"].dt.hour.map(shift_of)
    fact = fact.merge(risk, on="wafer_id", how="left")      # 前 500 片没有风险分，留空
    # 风险排名：1 = 风险最高。分数一样时，先生产的排前面
    fact["risk_rank"] = fact["risk_score"].rank(method="first", ascending=False).astype("Int64")
    return fact[["wafer_id", "tested_at", "date", "shift", "is_fail", "risk_score", "risk_rank"]]


def main() -> None:
    config.POWERBI.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(config.PROCESSED / "wafers.parquet")
    risk = pd.read_csv(config.OUTPUTS / "risk_scores.csv")[["wafer_id", "risk_score"]]

    # ---------- 1. 产品事实表 ----------
    fact = build_fact_wafer(table, risk)
    fact.to_csv(config.POWERBI / "fact_wafer.csv", index=False)

    # ---------- 2. 传感器事实表：只放 5 个重点传感器 ----------
    points = pd.read_csv(config.OUTPUTS / "spc_sensor_points.csv")
    points[["wafer_id", "sensor", "value", "rule", "phase"]].to_csv(config.POWERBI / "fact_sensor.csv", index=False)

    # ---------- 3. 日期维度 ----------
    days = pd.date_range(table["tested_at"].min().normalize(), table["tested_at"].max().normalize())
    names = np.array(["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
    pd.DataFrame({
        "date": days.date,
        "month": days.strftime("%Y-%m"),
        "week_start": (days - pd.to_timedelta(days.day_of_week, unit="D")).date,
        "weekday_no": days.day_of_week + 1,
        "weekday": names[days.day_of_week],
    }).to_csv(config.POWERBI / "dim_date.csv", index=False)

    # ---------- 4. 传感器维度：控制限和证据等级 ----------
    key = pd.read_csv(config.OUTPUTS / "key_sensors.csv")
    spc = pd.read_csv(config.OUTPUTS / "spc_sensor_summary.csv")[["sensor", "cl", "lcl", "ucl"]]
    dim = spc.merge(key[["sensor", "evidence", "auc", "q", "q_week"]], on="sensor")
    dim.to_csv(config.POWERBI / "dim_sensor.csv", index=False)

    # ---------- 5. 检查比例：给「假设分析」用的小表，不和别的表关联 ----------
    pd.DataFrame({"inspect_share": np.arange(1, 11) * 0.05}).round(2).to_csv(
        config.POWERBI / "inspect_share.csv", index=False)

    # ---------- 标准答案 ----------
    scored = fact.dropna(subset=["risk_rank"])
    day, watch = pd.to_datetime(fact["date"]), points[points["phase"] == "监控"]
    answers = {
        "产品数": len(fact), "不良数": int(fact["is_fail"].sum()),
        "良率": round(1 - fact["is_fail"].mean(), 4),
        "不良率 7 天": round(fact.loc[day > day.max() - pd.Timedelta(days=7), "is_fail"].mean(), 4),
        "稳定期不良率": round(fact.loc[day.between(config.STABLE_START, config.STABLE_END), "is_fail"].mean(), 4),
        "规则 1 报警数": int((watch["rule"] == 1).sum()),
        "任意规则报警率": round((watch["rule"] > 0).mean(), 4),
        "有风险分的产品数": len(scored), "有风险分的不良数": int(scored["is_fail"].sum()),
        "各传感器": {s: {"规则 1 报警数": int((g["rule"] == 1).sum()), "任意规则报警率": round((g["rule"] > 0).mean(), 4)}
                   for s, g in watch.groupby("sensor")},
        "各检查比例": {},
    }
    for share in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        n = int(round(len(scored) * share))
        caught = int(scored.loc[scored["risk_rank"] <= n, "is_fail"].sum())
        answers["各检查比例"][f"{share:.0%}"] = {
            "需检查": n, "抓到": caught, "抓到比例": round(caught / scored["is_fail"].sum(), 4),
            "总成本": n * config.COST_INSPECT + (int(scored["is_fail"].sum()) - caught) * config.COST_ESCAPE,
        }
    (config.ROOT / "powerbi" / "expected_answers.json").write_text(
        json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")
    write_workbook()
    dax = config.ROOT / "powerbi" / "measures.dax"
    dax.with_name("all_measures.dax").write_text(define_script(dax.read_text(encoding="utf-8")), encoding="utf-8")
    for f in sorted(config.POWERBI.glob("*.csv")):
        print(f"{f.name:<20}{len(pd.read_csv(f)):>7,} 行")


if __name__ == "__main__":
    main()
