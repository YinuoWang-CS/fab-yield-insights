"""第 4 步：运行 sql/analysis.sql 里的 10 条查询，每条的结果存成一个 CSV。"""
import re

import duckdb
import pandas as pd

import config


def split_queries(text: str) -> dict[str, str]:
    """按「-- name: 名字」把一个 SQL 文件拆成多条查询。"""
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    # 拆完的结果是 [开头文字, 名字1, 查询1, 名字2, 查询2, ...]
    return dict(zip(parts[1::2], parts[2::2]))


def run_all(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    text = (config.ROOT / "sql" / "analysis.sql").read_text(encoding="utf-8")
    return {name: con.execute(sql).df() for name, sql in split_queries(text).items()}


def main() -> None:
    with duckdb.connect(str(config.DB_FILE), read_only=True) as con:
        for name, df in run_all(con).items():
            df.to_csv(config.OUTPUTS / f"{name}.csv", index=False)
            print(f"{name:<28}{len(df):>4} 行")


if __name__ == "__main__":
    main()
