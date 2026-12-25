"""第 1 步：读取原始数据，并检查文件有没有问题。"""
import gzip
import hashlib
import io

import pandas as pd

import config


def load_raw() -> pd.DataFrame:
    """读取压缩的 CSV。返回 1567 行 × 592 列（时间 + 590 个传感器 + 标签）。"""
    content = gzip.decompress(config.RAW_FILE.read_bytes())

    # 检查 1：文件指纹对不对。防止下载不完整或被改过
    digest = hashlib.sha256(content).hexdigest()
    if digest != config.RAW_SHA256:
        raise ValueError(f"原始文件的指纹不对，文件可能损坏：{digest}")

    # 时间先当普通文字读进来。不让 pandas 自动猜格式，因为自动猜正是出错的原因（见第 2 步）
    df = pd.read_csv(io.BytesIO(content), dtype={"Time": str})

    # 检查 2：行数和不良品数要和官方说明一致
    fails = int((df["Pass/Fail"] == 1).sum())
    if len(df) != config.EXPECTED_ROWS or fails != config.EXPECTED_FAILS:
        raise ValueError(f"行数或不良品数不对：{len(df)} 行，{fails} 片不良")
    return df


if __name__ == "__main__":
    raw = load_raw()
    print(f"读取完成：{raw.shape[0]} 片产品，{raw.shape[1] - 2} 个传感器")
