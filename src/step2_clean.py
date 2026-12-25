"""第 2 步：清洗。

做三件事：
1. 修复时间：公开版本的 CSV 把一部分日期的「日」和「月」弄反了
2. 整理标签：-1 / 1 改成 0 / 1（1 = 不良）
3. 给 590 个传感器做体检：常数列、重复列、缺失太多的列都不用
"""
import json

import numpy as np
import pandas as pd

import config
from src.step1_load import load_raw


def fix_swapped_dates(text: pd.Series) -> pd.Series:
    """修复日月颠倒的日期。

    原始数据的格式是「日/月/年」，例如 01/08/2008 是 8 月 1 日。
    有人用工具转存时，工具按「月/日/年」去读，就变成了 1 月 8 日。
    「日」大于 12 的日期（例如 19/07/2008）没法当成月份，所以没有被弄反。

    因此规则很简单：现在的「日」≤ 12 的，说明被弄反过，换回来。
    """
    t = pd.to_datetime(text, format="%Y-%m-%d %H:%M:%S")
    swapped = t.dt.day <= 12
    fixed = pd.to_datetime(
        {
            "year": t.dt.year,
            # 被弄反的行：真正的月 = 现在的日，真正的日 = 现在的月
            "month": np.where(swapped, t.dt.day, t.dt.month),
            "day": np.where(swapped, t.dt.month, t.dt.day),
            "hour": t.dt.hour,
            "minute": t.dt.minute,
            "second": t.dt.second,
        }
    )
    return fixed


def profile_sensors(x: pd.DataFrame) -> pd.DataFrame:
    """给每个传感器做体检，标出保留还是剔除，以及原因。"""
    missing = x.isna().mean()                   # 缺失率
    unique = x.nunique()                        # 有几个不同的值
    duplicated = x.T.duplicated()               # 和前面某一列完全一样

    status = pd.Series("保留", index=x.columns)
    # 从后往前写，前面的原因优先级更高
    status[missing > config.MAX_MISSING] = "剔除：缺失超过一半"
    status[duplicated] = "剔除：和别的列重复"
    status[unique <= 1] = "剔除：数值从不变化"
    return pd.DataFrame(
        {
            "sensor": x.columns,
            "missing_rate": missing.values.round(4),
            "n_unique": unique.values,
            "status": status.values,
        }
    )


def clean() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = load_raw()

    # ---------- 1. 修复时间 ----------
    before = pd.to_datetime(raw["Time"], format="%Y-%m-%d %H:%M:%S")
    fixed = fix_swapped_dates(raw["Time"])
    # 证据：原始文件是按时间顺序记录的。修复后，1567 行的时间应该从头到尾不倒退
    if not fixed.is_monotonic_increasing:
        raise ValueError("修复后的时间仍然有倒退，说明规则不对")

    # ---------- 2. 整理标签 ----------
    wafers = pd.DataFrame(
        {
            "wafer_id": np.arange(1, len(raw) + 1),         # 按生产顺序编号
            "tested_at": fixed,
            "is_fail": (raw["Pass/Fail"] == 1).astype(int),  # 1 = 不良，0 = 合格
        }
    )

    # ---------- 3. 传感器体检 ----------
    x = raw.drop(columns=["Time", "Pass/Fail"])
    x.columns = [f"S{int(c):03d}" for c in x.columns]       # 0 -> S000，方便排序
    profile = profile_sensors(x)
    keep = profile.loc[profile["status"] == "保留", "sensor"].tolist()

    table = pd.concat([wafers, x[keep]], axis=1)
    summary = {
        "wafers": len(raw),
        "fails": int(wafers["is_fail"].sum()),
        "dates_swapped": int((before != fixed).sum()),
        "range_before": [str(before.min()), str(before.max())],
        "range_after": [str(fixed.min()), str(fixed.max())],
        "backward_steps_before": int((before.diff() < pd.Timedelta(0)).sum()),
        "backward_steps_after": int((fixed.diff() < pd.Timedelta(0)).sum()),
        "sensors_total": x.shape[1],
        "sensors_kept": len(keep),
        "status_counts": profile["status"].value_counts().to_dict(),
    }
    return table, profile, summary


def main() -> None:
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    config.OUTPUTS.mkdir(exist_ok=True)
    table, profile, summary = clean()
    table.to_parquet(config.PROCESSED / "wafers.parquet", index=False)
    table.to_csv(config.PROCESSED / "wafers.csv", index=False)      # 给 R 用
    profile.to_csv(config.OUTPUTS / "sensor_profile.csv", index=False)
    (config.OUTPUTS / "clean_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"修复日期 {summary['dates_swapped']} 行；"
          f"时间倒退的次数 {summary['backward_steps_before']} → {summary['backward_steps_after']}")
    print(f"传感器 {summary['sensors_total']} → 保留 {summary['sensors_kept']}")


if __name__ == "__main__":
    main()
