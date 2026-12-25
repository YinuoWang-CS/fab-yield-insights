"""Power BI 文件的测试：DAX 里写的表名、列名、度量值名，必须真的存在。"""
import re

import openpyxl
import pandas as pd

import config
from src.step9_export_powerbi import SHEETS, define_script

FOLDER = config.ROOT / "powerbi"


def test_dax_uses_only_existing_names():
    script = define_script((FOLDER / "measures.dax").read_text(encoding="utf-8"))
    columns = {f.stem: set(pd.read_csv(f, nrows=1).columns) for f in config.POWERBI.glob("*.csv")}
    measures = set(re.findall(r"MEASURE fact_wafer\[(.+?)\]", script))
    assert len(measures) == 26
    body = re.sub(r"MEASURE fact_wafer\[.+?\]", "", script)
    for table, column in re.findall(r"(\w+)\[(.+?)\]", body):
        assert column in columns[table], f"{table} 里没有 {column}"
    assert set(re.findall(r"(?<!\w)\[(.+?)\]", body)) <= measures


def test_pasted_script_is_up_to_date():
    # 改了 measures.dax 以后，要重新运行第 9 步
    script = define_script((FOLDER / "measures.dax").read_text(encoding="utf-8"))
    assert (FOLDER / "all_measures.dax").read_text(encoding="utf-8") == script


def test_workbook_holds_the_same_five_tables():
    book = openpyxl.load_workbook(FOLDER / "fab_yield.xlsx")
    for name, sheet in SHEETS.items():
        ws, csv = book[sheet], pd.read_csv(config.POWERBI / f"{name}.csv")
        assert list(ws.tables) == [name]
        assert (ws.max_row - 1, [c.value for c in ws[1]]) == (len(csv), list(csv.columns))
    assert book["产品"]["C2"].is_date                                    # 日期是真正的日期，不是文字
