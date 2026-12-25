"""统计函数。都是「输入数组、输出数字」的纯函数，方便写测试。"""
import numpy as np
from scipy import stats


def auc_effect(fail: np.ndarray, ok: np.ndarray) -> tuple[float, float]:
    """Mann-Whitney U 检验：两组数的分布有没有差别。

    返回 (AUC, p 值)。
    AUC 的意思：随机抽一片不良品和一片合格品，不良品读数更高的概率。
    0.5 = 完全没有区别；离 0.5 越远，区别越大。
    """
    u, p = stats.mannwhitneyu(fail, ok, alternative="two-sided", method="asymptotic")
    return u / (len(fail) * len(ok)), float(p)


def stratified_rank_test(value: np.ndarray, is_fail: np.ndarray, stratum: np.ndarray) -> tuple[float, float]:
    """van Elteren 检验：分层的 Mann-Whitney 检验。

    只在「同一周」里面比较不良品和合格品，再把各周的结果合起来。
    这样就排除了「时间」的干扰：某个传感器的读数随时间慢慢变，不良率也随时间变，
    两者看起来有关，其实可能只是都跟着时间走。

    返回 (z 值, p 值)。
    """
    total, variance = 0.0, 0.0
    for week in np.unique(stratum):
        m = stratum == week
        v, y = value[m], is_fail[m]
        n, n1 = len(v), int(y.sum())
        n0 = n - n1
        if n1 == 0 or n0 == 0:                  # 这一周只有一种结果，没法比较
            continue
        rank = stats.rankdata(v)                # 在这一周里排名次
        w = rank[y == 1].sum()                  # 不良品的名次之和
        expected = n1 * (n + 1) / 2             # 如果没有差别，名次之和应该是多少
        _, tie = np.unique(v, return_counts=True)
        tie_term = (tie**3 - tie).sum() / (n * (n - 1))      # 并列名次的修正
        var = n1 * n0 / 12 * ((n + 1) - tie_term)
        weight = 1 / (n + 1)                    # van Elteren 权重：不让样本多的周说了算
        total += weight * (w - expected)
        variance += weight**2 * var
    if variance == 0:
        return 0.0, 1.0
    z = total / np.sqrt(variance)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH 校正：同时检验几百个传感器时，控制「误报」的比例。

    检验 446 次，就算全都没有差别，按 p < 0.05 也会有大约 22 个「碰巧显著」。
    """
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)                       # 从小到大排
    adjusted = p[order] * n / np.arange(1, n + 1)
    # 从最大的开始往回取最小值，保证校正后的顺序不乱
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def bootstrap_auc_ci(y: np.ndarray, score: np.ndarray, times: int = 2000, seed: int = 0) -> tuple[float, float]:
    """AUC 的 95% 置信区间：把样本有放回地重抽 2000 次，看 AUC 在什么范围里晃动。"""
    rng = np.random.default_rng(seed)
    pos, neg = score[y == 1], score[y == 0]
    values = []
    for _ in range(times):
        # 不良品和合格品分开抽，保证每次都有足够的不良品
        a = rng.choice(pos, len(pos))
        b = rng.choice(neg, len(neg))
        rank = stats.rankdata(np.concatenate([a, b]))
        u = rank[: len(a)].sum() - len(a) * (len(a) + 1) / 2
        values.append(u / (len(a) * len(b)))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)
