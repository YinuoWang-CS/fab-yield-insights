"""所有图片共用的样式：颜色、字体、线条。"""
import matplotlib

matplotlib.use("Agg")                           # 只存图片，不弹窗口
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 颜色按固定顺序使用，色弱的人也能分清
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED = "#dc3c3d"                                 # 只用来表示「异常 / 不良」
INK, MUTED, GRID, PALE = "#191919", "#666666", "#e6e6e6", "#c9ced6"

# 不同电脑装的中文字体不一样，按顺序找第一个能用的
CHINESE_FONTS = ["PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti", "Arial Unicode MS",
                 "Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei"]


def setup() -> None:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in CHINESE_FONTS if f in installed), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": font, "font.size": 11, "axes.unicode_minus": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
    })


def title(ax, main: str, sub: str = "") -> None:
    """左对齐的标题：第一行说结论，第二行说明画的是什么。"""
    ax.set_title(main, loc="left", fontsize=13, fontweight="bold", color=INK, pad=26 if sub else 10)
    if sub:
        ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")


def save(fig, path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("已保存", path.name)
