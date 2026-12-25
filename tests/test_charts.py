"""控制图和 Power BI 数据的测试。"""
import numpy as np
import pandas as pd
import pytest

from src.step2_clean import clean
from src.step6_spc import sensor_chart, weekly_p_chart
from src.step9_export_powerbi import build_fact_wafer


def test_weekly_chart_alarms_only_in_the_right_week():
    week, stable_rate = weekly_p_chart(clean()[0])
    stable = week[(week["week_start"] >= pd.Timestamp("2008-09-01").date())
                  & (week["week_start"] <= pd.Timestamp("2008-09-22").date())]
    assert stable_rate == pytest.approx(stable["fails"].sum() / stable["wafers"].sum())     # 9 月的 4 个整周
    assert week.loc[week["signal_stable"] == "异常偏高", "week_start"].astype(str).tolist() == ["2008-09-29"]


def test_sensor_limits_use_early_good_wafers_only():
    value = np.array([10.0, 12, 11, 99, 13, 12] + [50.0] * 14)          # 前 30% 是 6 片，其中 99 是不良品
    table = pd.DataFrame({"wafer_id": range(1, 21), "tested_at": pd.date_range("2008-07-19", periods=20),
                          "is_fail": [0, 0, 0, 1, 0, 0] + [0] * 14, "S001": value})
    points, info = sensor_chart(table, "S001")
    assert info["cl"] == pytest.approx(np.mean([10, 12, 11, 13, 12]))   # 99 和后面的 50 都没有算进去
    assert (info["monitored"], info["alarms"]) == (14, 14)


def test_risk_rank_starts_from_the_highest_risk():
    table = pd.DataFrame({"wafer_id": [1, 2, 3, 4], "is_fail": 0, "tested_at": pd.to_datetime(
        ["2008-07-19 07:59", "2008-07-19 08:00", "2008-07-19 15:59", "2008-07-19 16:00"])})
    risk = pd.DataFrame({"wafer_id": [2, 3, 4], "risk_score": [0.2, 0.9, 0.2]})
    fact = build_fact_wafer(table, risk)
    assert fact["risk_rank"].tolist() == [pd.NA, 2, 1, 3]               # 没有分数的留空；分数一样，先生产的在前
    assert fact["shift"].tolist() == ["夜班", "早班", "早班", "中班"]     # 换班时间的边界
