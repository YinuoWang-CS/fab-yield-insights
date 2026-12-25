"""数据库的测试：建库后，数量和关系要对得上；SQL 的结果和 pandas 另外算的一样。"""
import duckdb
import pandas as pd
import pytest

from src.step2_clean import clean
from src.step3_build_db import build
from src.step4_sql_analysis import run_all


@pytest.fixture(scope="module")
def con():
    table, profile, _ = clean()
    connection = duckdb.connect(":memory:")             # 内存数据库，不碰真正的文件
    build(table, profile, connection)
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def wafers():
    return clean()[0][["wafer_id", "tested_at", "is_fail"]]


def test_row_counts(con):
    assert con.execute("SELECT COUNT(*), SUM(is_fail) FROM fact_wafer").fetchone() == (1567, 104)


def test_every_wafer_has_a_date(con):
    orphans = con.execute("""
        SELECT COUNT(*) FROM fact_wafer w LEFT JOIN dim_date d USING (date_key) WHERE d.date_key IS NULL
    """).fetchone()[0]
    assert orphans == 0


def test_all_queries_run_and_agree(con):
    r = run_all(con)
    assert len(r) == 10
    # 不同查询算出来的不良总数必须一样
    assert r["q01_overview"]["fails"][0] == r["q02_monthly_yield"]["fails"].sum() == 104
    assert r["q03_weekly_yield"]["fails"].sum() == r["q05_shift_weekday"]["fails"].sum() == 104
    # 累计良率走到最后一周，应该等于总良率
    assert r["q03_weekly_yield"]["cumulative_yield_pct"].iloc[-1] == r["q01_overview"]["yield_pct"][0]


def test_moving_average_matches_pandas(con, wafers):
    day = wafers.set_index("tested_at")["is_fail"].resample("D").agg(["size", "sum"])   # 没生产的日子是 0
    last7 = day.rolling(7, min_periods=1).sum()                                         # 先加总，再相除
    expected = 100 * last7["sum"] / last7["size"]
    result = run_all(con)["q04_daily_moving_average"]["fail_rate_7d_pct"]
    assert result.to_numpy() == pytest.approx(expected.to_numpy(), abs=0.0051)           # SQL 只保留两位小数


def test_longest_good_runs_match_a_simple_loop(con, wafers):
    runs, current = [], 0
    for fail in wafers["is_fail"]:                      # 一片一片数，最笨但最不会错的方法
        if fail:
            runs.append(current)
            current = 0
        else:
            current += 1
    runs.append(current)
    assert run_all(con)["q06_longest_good_runs"]["good_wafers"].tolist() == sorted(runs, reverse=True)[:5]


def test_fail_clusters_match_pandas(con, wafers):
    y = wafers["is_fail"]
    after_fail = y[y.shift(1) == 1]
    row = run_all(con)["q07_fail_clusters"].set_index("situation").loc["上一片不良"]
    assert (row["wafers"], row["fails"]) == (len(after_fail), after_fail.sum())
    assert row["fail_rate_pct"] == pytest.approx(100 * after_fail.mean(), abs=0.01)


def test_sensor_gap_matches_pandas(con):
    table = clean()[0]
    top = run_all(con)["q08_sensor_gap"].iloc[0]
    v, fail = table[top["sensor"]], table["is_fail"] == 1
    assert top["gap_in_sd"] == pytest.approx((v[fail].mean() - v[~fail].mean()) / v.std(), abs=0.001)
