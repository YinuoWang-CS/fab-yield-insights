"""第 3 步：把清洗好的数据装进 DuckDB 数据库（星型模型）。"""
import duckdb
import pandas as pd

import config


def shift_of(hour: int) -> str:
    """按测试时间分班次：8–16 点早班，16–24 点中班，0–8 点夜班。"""
    if 8 <= hour < 16:
        return "早班"
    if hour >= 16:
        return "中班"
    return "夜班"


def build(table: pd.DataFrame, profile: pd.DataFrame, con: duckdb.DuckDBPyConnection) -> None:
    con.execute((config.ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))

    # ---------- 日期维度：从第一天到最后一天，中间没生产的日子也要有 ----------
    days = pd.date_range(table["tested_at"].min().normalize(), table["tested_at"].max().normalize())
    dim_date = pd.DataFrame(
        {
            "date_key": days.strftime("%Y%m%d").astype(int),
            "full_date": days.date,
            "year_month": days.strftime("%Y-%m"),
            "week_start": (days - pd.to_timedelta(days.day_of_week, unit="D")).date,
            "weekday": days.day_of_week + 1,
            "is_weekend": days.day_of_week >= 5,
        }
    )
    con.register("dim_date_df", dim_date)
    con.execute("INSERT INTO dim_date SELECT * FROM dim_date_df")

    con.register("profile_df", profile[["sensor", "missing_rate", "n_unique", "status"]])
    con.execute("INSERT INTO dim_sensor SELECT * FROM profile_df")

    # ---------- 事实表 1：产品 ----------
    wafer = pd.DataFrame(
        {
            "wafer_id": table["wafer_id"],
            "tested_at": table["tested_at"],
            "date_key": table["tested_at"].dt.strftime("%Y%m%d").astype(int),
            "shift": table["tested_at"].dt.hour.map(shift_of),
            "is_fail": table["is_fail"],
        }
    )
    con.register("wafer_df", wafer)
    con.execute("INSERT INTO fact_wafer SELECT * FROM wafer_df")

    # ---------- 事实表 2：宽表变长表 ----------
    sensors = [c for c in table.columns if c.startswith("S")]
    long = (
        table[["wafer_id", *sensors]]
        .melt(id_vars="wafer_id", var_name="sensor", value_name="value")  # 446 列 → 3 列
        .dropna(subset=["value"])                                         # 缺失的不存
    )
    con.register("long_df", long)
    con.execute("INSERT INTO fact_measurement SELECT * FROM long_df")


def main() -> None:
    table = pd.read_parquet(config.PROCESSED / "wafers.parquet")
    profile = pd.read_csv(config.OUTPUTS / "sensor_profile.csv")
    config.DB_FILE.unlink(missing_ok=True)      # 每次重建，保证结果可重复
    with duckdb.connect(str(config.DB_FILE)) as con:
        build(table, profile, con)
        for name in ("dim_date", "dim_sensor", "fact_wafer", "fact_measurement"):
            n = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            print(f"{name:<18}{n:>9,} 行")


if __name__ == "__main__":
    main()
