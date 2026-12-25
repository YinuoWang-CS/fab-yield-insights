"""控制图公式的测试：都用能手算的小例子。"""
import numpy as np
import pytest

from src.spc import Limits, cpk, imr_limits, p_chart, western_electric


def test_imr_limits_by_hand():
    # 读数 10, 12, 11, 13：移动极差 2, 1, 2，平均 5/3，sigma = (5/3)/1.128
    lim = imr_limits(np.array([10, 12, 11, 13]))
    sigma = (5 / 3) / 1.128
    assert lim.center == 11.5
    assert lim.upper == pytest.approx(11.5 + 3 * sigma)
    assert lim.lower == pytest.approx(11.5 - 3 * sigma)


def test_imr_ignores_missing():
    a = imr_limits(np.array([10, np.nan, 12, 11, 13]))
    b = imr_limits(np.array([10, 12, 11, 13]))
    assert a == b


def test_p_chart_limit_is_wider_for_small_samples():
    # 不良率一样，但第一周只有 20 片，第二周有 2000 片
    _, center, low, high = p_chart([2, 200], [20, 2000])
    assert center == pytest.approx(0.1)
    assert high[0] > high[1]
    assert low[0] == 0                                  # 下限不能是负数


@pytest.mark.parametrize("points, expected_rule", [
    ([0, 0, 3.5], 1),                                   # 1 个点超出 3 倍
    ([2.5, 0, 2.5], 2),                                 # 3 个里有 2 个超出 2 倍
    ([1.5, 1.5, 0, 1.5, 1.5], 3),                       # 5 个里有 4 个超出 1 倍
    ([0.5] * 8, 4),                                     # 连续 8 个在同一侧
    ([0.5, -0.5] * 4, 0),                               # 正常波动，不报警
])
def test_western_electric_rules(points, expected_rule):
    lim = Limits(center=0, lower=-3, upper=3, sigma=1)
    assert western_electric(np.array(points), lim)[-1] == expected_rule


def test_opposite_sides_do_not_count_together():
    # 一个在上、一个在下，不算「同一侧」
    lim = Limits(0, -3, 3, 1)
    assert western_electric(np.array([2.5, 0, -2.5]), lim)[-1] == 0


def test_cpk_uses_the_closer_side():
    x = np.array([9, 11, 9, 11, 9, 11])                 # 平均 10，移动极差都是 2
    s = 2 / 1.128
    assert cpk(x, lsl=0, usl=16) == pytest.approx(6 / (3 * s))      # 上限更近，由上限决定
