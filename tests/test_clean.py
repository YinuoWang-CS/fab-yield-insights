"""清洗步骤的测试。"""
import pandas as pd

from src.step2_clean import clean, fix_swapped_dates, profile_sensors


def test_swapped_date_is_fixed():
    # 1 月 8 日其实是 8 月 1 日；7 月 19 日没有被弄反，不能动
    text = pd.Series(["2008-01-08 02:02:00", "2008-07-19 11:55:00"])
    fixed = fix_swapped_dates(text)
    assert fixed.tolist() == [pd.Timestamp("2008-08-01 02:02:00"), pd.Timestamp("2008-07-19 11:55:00")]


def test_same_day_and_month_stays():
    # 8 月 8 日，日和月一样，换不换都对
    assert fix_swapped_dates(pd.Series(["2008-08-08 01:00:00"]))[0] == pd.Timestamp("2008-08-08 01:00:00")


def test_day_12_is_swapped_but_day_13_is_not():
    # 边界：月份最大是 12。「日」是 12 时可能被弄反，是 13 时不可能
    fixed = fix_swapped_dates(pd.Series(["2008-08-12 00:00:00", "2008-08-13 00:00:00"]))
    assert fixed.tolist() == [pd.Timestamp("2008-12-08"), pd.Timestamp("2008-08-13")]


def test_profile_marks_useless_sensors():
    x = pd.DataFrame({
        "good": [1.0, 2.0, 3.0, 4.0],
        "constant": [5.0, 5.0, 5.0, 5.0],
        "empty": [None, None, None, 1.0],
        "copy": [1.0, 2.0, 3.0, 4.0],
    })
    status = profile_sensors(x).set_index("sensor")["status"]
    assert status["good"] == "保留"
    assert status["constant"] == "剔除：数值从不变化"
    assert status["copy"] == "剔除：和别的列重复"
    assert status["empty"].startswith("剔除")


def test_real_data_summary():
    table, _, s = clean()
    assert (s["wafers"], s["fails"], s["sensors_kept"]) == (1567, 104, 446)
    assert s["dates_swapped"] == 582
    assert s["backward_steps_after"] == 0               # 修复后时间不再倒退
    assert table["wafer_id"].is_unique
