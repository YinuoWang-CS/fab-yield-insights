"""第 8 步：画图。图里的数字全部来自前面几步的输出。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.plot_style import AQUA, BLUE, INK, MUTED, ORANGE, PALE, RED, save, setup, title
from src.step1_load import load_raw


def fig1_dates(table: pd.DataFrame) -> None:
    """修复日期之前和之后，每月的产量和不良率。"""
    before = pd.to_datetime(load_raw()["Time"], format="%Y-%m-%d %H:%M:%S")
    months = pd.period_range("2008-01", "2008-12", freq="M")
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
    for ax, t, name in ((axes[0], before, "修复前：看起来生产了 12 个月，看不出趋势"),
                        (axes[1], table["tested_at"], "修复后：其实只有 3 个月（7/19 到 10/17），不良率从 22% 降到 3%，10 月又回升")):
        g = table["is_fail"].groupby(t.dt.to_period("M")).agg(["size", "mean"]).reindex(months)
        ax.bar(range(12), g["size"].fillna(0), width=0.5, color=BLUE)
        for i, (n, r) in enumerate(zip(g["size"], g["mean"])):
            if n > 0:
                ax.text(i, n + 12, f"{r:.1%}", ha="center", fontsize=10, color=INK)
        title(ax, name)
        ax.set_ylabel("产品数（片）")
        ax.set_ylim(0, 690)
    axes[1].set_xticks(range(12), [f"{m} 月" for m in range(1, 13)])
    fig.text(0.125, 0.015, "柱子 = 当月产品数，数字 = 当月不良率", color=MUTED, fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    save(fig, config.FIGURES / "fig1_date_bug.png")


def fig2_p_chart() -> None:
    w = pd.read_csv(config.OUTPUTS / "spc_weekly_p_chart.csv", parse_dates=["week_start"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(w))
    ax.plot(x, w["fail_rate"] * 100, color=BLUE, marker="o", markersize=7, markeredgecolor="white",
            markeredgewidth=1.5, label="每周不良率", zorder=3)
    ax.step(x, w["ucl_all"] * 100, where="mid", color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)),
            label="上限：用全部 14 周的平均")
    ax.step(x, w["ucl_stable"] * 100, where="mid", color=ORANGE, linewidth=2, linestyle=(0, (6, 4)),
            label="上限：用 9 月稳定期的平均")
    alarm = (w["signal_all"] == "异常偏高") | (w["signal_stable"] == "异常偏高")
    ax.scatter(x[alarm], w.loc[alarm, "fail_rate"] * 100, s=130, facecolors="none", edgecolors=RED,
               linewidths=2, zorder=4, label="报警")
    for i in np.flatnonzero(alarm):
        ax.annotate(f"{w['fail_rate'][i]:.1%}", (x[i], w["fail_rate"][i] * 100), xytext=(11, 5),
                    textcoords="offset points", color=INK)
    ax.set_xticks(x[::2], w["week_start"].dt.strftime("%m-%d")[::2])
    ax.set_ylim(0, 30)
    ax.set_ylabel("不良率（%）")
    ax.set_xlabel("每周第一天（2008 年）")
    title(ax, "基线选得对，才看得到 9 月 29 日那一周的异常", "每周不良率的 p 控制图")
    ax.legend(loc="upper right", fontsize=10)
    save(fig, config.FIGURES / "fig2_weekly_p_chart.png")


def fig3_sensors() -> None:
    k = pd.read_csv(config.OUTPUTS / "key_sensors.csv")
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    qx, qy = -np.log10(k["q"]), -np.log10(k["q_week"])
    strong = k["evidence"].str.startswith(("A", "B"))
    time_only = k["evidence"].str.startswith("C")
    rest = ~(strong | time_only)
    ax.scatter(qx[rest], qy[rest], s=26, color=PALE, label=f"没有证据（{rest.sum()} 个）")
    ax.scatter(qx[time_only], qy[time_only], s=48, color=ORANGE, edgecolors="white", linewidths=1.2,
               label=f"只有普通检验显著，可能是时间造成的（{time_only.sum()} 个）")
    ax.scatter(qx[strong], qy[strong], s=60, color=BLUE, edgecolors="white", linewidths=1.2,
               label=f"排除时间干扰后仍然显著（{strong.sum()} 个）")
    cut = -np.log10(config.FDR_LEVEL)
    ax.axvline(cut, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.axhline(cut, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    s059 = k["sensor"] == "S059"
    ax.annotate("S059", (qx[s059].iloc[0], qy[s059].iloc[0]), xytext=(-6, 9), textcoords="offset points", ha="right")
    ax.set_xlabel("普通检验的证据强度（−log10 q），越往右越显著")
    ax.set_ylabel("分层检验的证据强度（−log10 q），越往上越显著")
    ax.set_ylim(-0.05, 2.05)
    title(ax, "20 个「显著」的传感器里，16 个可能只是跟着时间走", "每个点是一个传感器，虚线是显著的门槛（q = 0.05）")
    ax.legend(loc="upper right", fontsize=10)
    save(fig, config.FIGURES / "fig3_key_sensors.png")


def fig4_sensor_chart(sensor: str = "S059") -> None:
    d = pd.read_csv(config.OUTPUTS / "spc_sensor_points.csv", parse_dates=["tested_at"])
    d = d[d["sensor"] == sensor]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ok, bad = d[d["is_fail"] == 0], d[d["is_fail"] == 1]
    ax.scatter(ok["wafer_id"], ok["value"], s=9, color=BLUE, alpha=0.45, linewidths=0, label="合格品")
    ax.scatter(bad["wafer_id"], bad["value"], s=34, color=RED, edgecolors="white", linewidths=0.8, label="不良品")
    trend = d.set_index("wafer_id")["value"].rolling(100, min_periods=40, center=True).median()
    ax.plot(trend.index, trend, color=INK, linewidth=2, label="100 片移动中位数")
    end = d["wafer_id"].max()
    for col, name in (("ucl", "上限"), ("cl", "中心线"), ("lcl", "下限")):
        v = d[col].iloc[0]
        ax.axhline(v, color=MUTED, linewidth=1.4, linestyle=(0, (6, 4)))
        ax.text(end + 15, v, f"{name} {v:.1f}", va="center", color=MUTED, fontsize=10)
    ax.set_ylim(-35, 62)
    outside = d[d["value"] > 62]
    ax.text(end, 60, f"有 {len(outside)} 个点超出画面（最大 {outside['value'].max():.0f}）", ha="right", va="top",
            color=MUTED, fontsize=9)
    cut = int(config.EXPECTED_ROWS * config.BASELINE_SHARE)
    ax.axvspan(0, cut, color="#f3f5f8", zorder=0)
    ax.text(cut / 2, ax.get_ylim()[1] * 0.97, "建立基线", ha="center", va="top", color=MUTED)
    ax.set_xlabel("产品编号（按生产顺序）")
    ax.set_ylabel("传感器读数")
    ax.set_xlim(0, end)
    title(ax, f"{sensor} 在建立基线之后整体下移，控制限需要重新建立", "单值控制图（I 图），控制限只用前 30% 的合格品计算")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=10)
    save(fig, config.FIGURES / "fig4_sensor_control_chart.png")


def fig5_protocols() -> None:
    r = pd.read_csv(config.OUTPUTS / "model_results.csv")
    r = r[r["features"] == "传感器"].reset_index(drop=True)
    names = {"A 随机 5 折": "A 随机切分\n（会看到未来）", "B 时间切分": "B 时间切分\n（只训练一次）",
             "C 滚动重训": "C 滚动重训\n（最接近真实）"}
    colors = {"逻辑回归": BLUE, "随机森林": ORANGE, "LightGBM": AQUA}
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for j, (m, c) in enumerate(colors.items()):
        d = r[r["model"] == m]
        x = np.arange(3) + (j - 1) * 0.2
        ax.vlines(x, d["auc_low"], d["auc_high"], color=c, linewidth=2)
        ax.scatter(x, d["auc"], s=80, color=c, edgecolors="white", linewidths=1.5, zorder=3, label=m)
        for xi, v in zip(x, d["auc"]):
            ax.text(xi + 0.035, v, f"{v:.2f}", va="center", fontsize=10)
    ax.axhline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.text(2.5, 0.503, "0.5 = 瞎猜", ha="right", va="bottom", color=MUTED, fontsize=10)
    ax.set_xticks(range(3), names.values())
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.38, 0.84)
    ax.set_ylabel("AUC（越高越好）")
    title(ax, "随机切分让模型看起来好很多，按时间评估后只剩 0.52–0.63", "点 = AUC，竖线 = 95% 置信区间")
    ax.legend(loc="upper right", ncol=3, fontsize=10)
    save(fig, config.FIGURES / "fig5_model_protocols.png")


def fig6_gain() -> None:
    g = pd.read_csv(config.OUTPUTS / "inspection_gain.csv")
    rules = pd.read_csv(config.OUTPUTS / "rule_after_fail.csv")
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for name, c in (("模型：传感器 + 最近不良", BLUE), ("模型：只用传感器", ORANGE)):
        d = g[g["method"] == name]
        ax.plot(np.r_[0, d["inspect_share"]] * 100, np.r_[0, d["caught_share"]] * 100, color=c, label=name)
    ax.plot([0, 100], [0, 100], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), label="随机抽查")
    ax.scatter(rules["inspect_share"] * 100, rules["caught_share"] * 100, s=80, color=AQUA,
               edgecolors="white", linewidths=1.5, zorder=4, label="简单规则：不良之后，加检接下来的 k 片")
    for _, row in rules.iterrows():
        ax.annotate(f"k={int(row['follow'])}", (row["inspect_share"] * 100, row["caught_share"] * 100),
                    xytext=(-6, 8), textcoords="offset points", fontsize=10, ha="right")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 85)
    ax.set_xlabel("检查了多少产品（%）")
    ax.set_ylabel("抓到了多少不良品（%）")
    title(ax, "检查 10% 的产品，能抓到 36% 的不良品", "滚动重训的结果，1,067 片产品，45 片不良")
    ax.legend(loc="lower right", fontsize=10)
    save(fig, config.FIGURES / "fig6_inspection_gain.png")


def main() -> None:
    config.FIGURES.mkdir(exist_ok=True)
    setup()
    table = pd.read_parquet(config.PROCESSED / "wafers.parquet")
    fig1_dates(table)
    fig2_p_chart()
    fig3_sensors()
    fig4_sensor_chart()
    fig5_protocols()
    fig6_gain()


if __name__ == "__main__":
    main()
