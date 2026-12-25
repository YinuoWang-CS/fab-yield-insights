"""第 5 步：在 446 个传感器里，找出真正和不良有关的。

用两种检验，一严一松：
- 普通检验：把所有产品放在一起比较
- 分层检验：只在同一周里比较，排除时间的干扰
两种都通过的，才算 A 级证据。
"""
import numpy as np
import pandas as pd

import config
from src.stats_utils import auc_effect, benjamini_hochberg, stratified_rank_test


def rank_sensors(table: pd.DataFrame) -> pd.DataFrame:
    y = table["is_fail"].to_numpy()
    week = table["tested_at"].dt.to_period("W").astype(str).to_numpy()
    order = np.arange(len(table))

    rows = []
    for s in [c for c in table.columns if c.startswith("S")]:
        v = table[s].to_numpy(dtype=float)
        ok = ~np.isnan(v)                                   # 只用有读数的产品
        auc, p = auc_effect(v[ok & (y == 1)], v[ok & (y == 0)])
        z, p_week = stratified_rank_test(v[ok], y[ok], week[ok])
        # 漂移程度：读数和生产顺序的相关性，越大说明越随时间变
        drift = abs(pd.Series(v[ok]).corr(pd.Series(order[ok]), method="spearman"))
        rows.append((s, int(ok.sum()), auc, p, z, p_week, drift))

    out = pd.DataFrame(rows, columns=["sensor", "n", "auc", "p", "z_week", "p_week", "drift"])
    out["q"] = benjamini_hochberg(out["p"])
    out["q_week"] = benjamini_hochberg(out["p_week"])

    plain = out["q"] < config.FDR_LEVEL
    strict = out["q_week"] < config.FDR_LEVEL
    out["evidence"] = np.select(
        [plain & strict, strict, plain],
        ["A 两种检验都显著", "B 只有分层检验显著", "C 只有普通检验显著（可能是时间造成的）"],
        default="无证据",
    )
    return out.sort_values(["evidence", "p_week"]).reset_index(drop=True)


def main() -> None:
    table = pd.read_parquet(config.PROCESSED / "wafers.parquet")
    result = rank_sensors(table)
    result.to_csv(config.OUTPUTS / "key_sensors.csv", index=False, float_format="%.6g")
    raw = int((result["p"] < 0.05).sum())
    print(f"p < 0.05：{raw} 个；校正后：{int((result['q'] < config.FDR_LEVEL).sum())} 个；"
          f"再排除时间干扰：{int((result['q_week'] < config.FDR_LEVEL).sum())} 个")
    print(result[result["evidence"] != "无证据"]["evidence"].value_counts().to_string())
    print(result.head(6).to_string())


if __name__ == "__main__":
    main()
