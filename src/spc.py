"""SPC（统计过程控制）公式。全部是纯函数，测试在 tests/test_spc.py。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Limits:
    """控制图的三条线，加上标准差的估计值。"""
    center: float       # 中心线 CL
    lower: float        # 控制下限 LCL
    upper: float        # 控制上限 UCL
    sigma: float        # 过程标准差


def imr_limits(x: np.ndarray) -> Limits:
    """I-MR 控制图（单值-移动极差图）：每次只有一个读数时用它。

    标准差不用普通公式算，而是用「相邻两个读数之差」来估计：
        sigma = 平均移动极差 / 1.128
    原因：相邻产品之间的差别只包含正常波动；普通标准差会把长期漂移也算进去，
    控制限就会变得太宽，真正的异常反而看不出来。
    1.128 是统计常数 d2（两个数一组时的值）。
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        raise ValueError("至少需要 2 个读数")
    center = x.mean()
    sigma = np.abs(np.diff(x)).mean() / 1.128
    return Limits(center, center - 3 * sigma, center + 3 * sigma, sigma)


def p_chart(fails: np.ndarray, n: np.ndarray, p_bar: float | None = None):
    """p 控制图：监控不良率。

    每周产量不同，控制限也不同：产量越少，不良率越容易碰巧偏高，所以控制限要越宽。
    返回 (各周不良率, 中心线, 下限, 上限)。
    """
    fails, n = np.asarray(fails, dtype=float), np.asarray(n, dtype=float)
    p = fails / n
    center = fails.sum() / n.sum() if p_bar is None else p_bar
    se = np.sqrt(center * (1 - center) / n)
    return p, center, np.clip(center - 3 * se, 0, 1), np.clip(center + 3 * se, 0, 1)


def western_electric(x: np.ndarray, lim: Limits) -> np.ndarray:
    """西部电气规则：4 条判断「异常」的规则。返回每个点触发的规则编号，0 = 正常。

    规则 1：1 个点超出 3 倍标准差（突然的大变化）
    规则 2：连续 3 个点里有 2 个超出 2 倍标准差，而且在同一侧
    规则 3：连续 5 个点里有 4 个超出 1 倍标准差，而且在同一侧
    规则 4：连续 8 个点都在中心线的同一侧（慢慢的小偏移）
    """
    x = np.asarray(x, dtype=float)
    z = (x - lim.center) / lim.sigma            # 换算成「离中心线几个标准差」
    rule = np.zeros(len(z), dtype=int)
    for i in range(len(z)):
        if np.isnan(z[i]):
            continue
        for side in (1, -1):                    # 上侧、下侧分开看
            w = side * z
            if w[i] > 3:
                rule[i] = 1
            elif rule[i] == 0 and i >= 2 and w[i] > 2 and np.sum(w[i - 2:i + 1] > 2) >= 2:
                rule[i] = 2
            elif rule[i] == 0 and i >= 4 and w[i] > 1 and np.sum(w[i - 4:i + 1] > 1) >= 4:
                rule[i] = 3
            elif rule[i] == 0 and i >= 7 and np.all(w[i - 7:i + 1] > 0):
                rule[i] = 4
    return rule


def cpk(x: np.ndarray, lsl: float, usl: float) -> float:
    """过程能力指数 Cpk：过程有没有能力稳定地做出合格品。一般要求 ≥ 1.33。

    注意：它需要产品的规格上下限（客户要求）。SECOM 数据没有给规格限，
    所以本项目只实现并测试了这个函数，没有拿它去算 SECOM 的结果。
    控制限（过程自己的波动）和规格限（客户的要求）是两回事，不能互相代替。
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    s = np.abs(np.diff(x)).mean() / 1.128
    return float(min(usl - x.mean(), x.mean() - lsl) / (3 * s))
