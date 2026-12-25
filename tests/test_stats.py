"""统计函数的测试：和 statsmodels 对比，或者用已知答案的例子。"""
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.stats_utils import auc_effect, benjamini_hochberg, bootstrap_auc_ci, stratified_rank_test
from src.step7_model import eval_time, eval_walk, gain_table, history_features, rule_after_fail


def test_auc_extremes():
    assert auc_effect(np.array([5, 6, 7]), np.array([1, 2, 3]))[0] == 1.0       # 不良品全都更高
    assert auc_effect(np.array([1, 2, 3]), np.array([1, 2, 3]))[0] == 0.5       # 完全一样


def test_bh_matches_statsmodels():
    p = np.random.default_rng(0).uniform(size=200) ** 2
    assert benjamini_hochberg(p) == pytest.approx(multipletests(p, method="fdr_bh")[1])


def test_one_stratum_equals_plain_test():
    # 只有一层的时候，分层检验应该和普通检验完全一样。只留一位小数，故意制造很多并列名次
    rng = np.random.default_rng(1)
    v, y = rng.normal(size=80).round(1), np.array([1] * 20 + [0] * 60)
    _, p = stratified_rank_test(v, y, np.zeros(80))
    plain = stats.mannwhitneyu(v[y == 1], v[y == 0], method="asymptotic", use_continuity=False).pvalue
    assert p == pytest.approx(plain)


def test_van_elteren_weights():
    # 两周的产量差很多。用 SciPy 分别算每周的 U，再按公式 1/(n+1) 加权，结果应该一样
    rng = np.random.default_rng(4)
    v = rng.normal(size=230)
    y = np.array([1] * 10 + [0] * 20 + [1] * 15 + [0] * 185)
    week = np.array([0] * 30 + [1] * 200)
    top = bottom = 0.0
    for w in (0, 1):
        a, b = v[(week == w) & (y == 1)], v[(week == w) & (y == 0)]
        n = len(a) + len(b)
        u = stats.mannwhitneyu(a, b).statistic
        top += (u - len(a) * len(b) / 2) / (n + 1)
        bottom += len(a) * len(b) * (n + 1) / 12 / (n + 1) ** 2
    assert stratified_rank_test(v, y, week)[0] == pytest.approx(top / np.sqrt(bottom))


def test_stratified_test_removes_time_confounding():
    """制造一个「假关联」：第二周的读数更高、不良也更多，但每一周内部都没有关系。"""
    rng = np.random.default_rng(2)
    week = np.repeat([0, 1], 1000)
    value = rng.normal(size=2000) + week * 3            # 第二周整体高 3
    fail = (rng.uniform(size=2000) < np.where(week == 1, 0.30, 0.03)).astype(int)
    plain_p = auc_effect(value[fail == 1], value[fail == 0])[1]
    _, strat_p = stratified_rank_test(value, fail, week)
    assert plain_p < 1e-10                              # 普通检验上当了
    assert strat_p > 0.05                               # 分层检验没有上当


def test_bootstrap_interval_contains_the_point():
    rng = np.random.default_rng(3)
    y = np.array([1] * 30 + [0] * 300)
    score = rng.normal(size=330) + y
    lo, hi = bootstrap_auc_ci(y, score, times=300)
    assert lo < stats.mannwhitneyu(score[y == 1], score[y == 0]).statistic / 9000 < hi


def test_history_features_never_see_the_present():
    # 把最后一片改成不良，它自己那一行的特征不能变，否则就是偷看答案
    y = np.zeros(20, dtype=int)
    changed = y.copy()
    changed[-1] = 1
    assert history_features(y).equals(history_features(changed))


def test_rule_after_fail():
    y = np.array([0, 1, 1, 0, 0, 0])
    r = rule_after_fail(y, start=0, follow=1)           # 不良之后加检 1 片
    assert (r["inspected"], r["caught"]) == (2, 1)      # 检查第 3、4 片，抓到第 3 片


def test_gain_table_at_full_inspection():
    y = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 0] * 4)
    g = gain_table(y, np.linspace(0, 1, 40))
    assert g.iloc[-1]["caught_share"] == 1.0            # 全检一定全抓到


def test_gain_table_by_hand():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 1] + [0] * 10)             # 20 片，3 片不良
    score = np.zeros(20)
    score[[0, 1, 7]] = [0.9, 0.8, 0.7]                                  # 风险最高的 3 片里，有 2 片真的不良
    row = gain_table(y, score).set_index("inspect_share").loc[0.15]     # 检查 15% = 3 片
    assert (row["inspected"], row["caught"]) == (3, 2)
    assert row["lift"] == pytest.approx((2 / 3) / 0.15)
    assert row["cost"] == 3 * 10 + 1 * 200                              # 检查 3 片，漏掉 1 片


class PastOnly:
    """假模型：预测时检查，要预测的产品是不是都排在训练数据后面。"""

    def fit(self, x, y):
        self.seen = x.index.max()
        assert len(x) == len(y)
        return self

    def predict_proba(self, x):
        assert x.index.min() > self.seen, "训练时看到了未来"
        return np.zeros((len(x), 2))


@pytest.mark.parametrize("evaluate, tested", [(eval_walk, 120), (eval_time, 186)])
def test_models_are_trained_on_the_past_only(evaluate, tested):
    x = pd.DataFrame({"S000": np.arange(620.0)})
    index, score = evaluate(PastOnly, x, np.zeros(620))
    assert len(index) == len(score) == tested
