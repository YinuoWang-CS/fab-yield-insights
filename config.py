"""项目的所有设置都放在这里。想改参数，只改这个文件。"""
from pathlib import Path

# ===== 路径 =====
ROOT = Path(__file__).resolve().parent          # 项目根目录
RAW_FILE = ROOT / "data" / "raw" / "uci-secom.csv.gz"   # 原始数据（已随仓库提供）
PROCESSED = ROOT / "data" / "processed"         # 清洗后的数据
DB_FILE = ROOT / "data" / "fab.duckdb"          # DuckDB 数据库文件
OUTPUTS = ROOT / "outputs"                      # 所有分析结果（CSV / JSON）
FIGURES = ROOT / "figures"                      # 图片
POWERBI = ROOT / "powerbi" / "data"             # 给 Power BI 用的表

# ===== 数据校验 =====
# 文件内容的指纹。内容只要变一个字节，指纹就会不同，程序会立刻报错
RAW_SHA256 = "e8b8187ce276db148707b5103463aa0f35cb8e521da2bc697c0fd45a6b06ad0f"
EXPECTED_ROWS = 1567                            # 数据说明里写的产品数
EXPECTED_FAILS = 104                            # 数据说明里写的不良品数

# ===== 清洗 =====
MAX_MISSING = 0.50                              # 缺失超过 50% 的传感器不用

# ===== 统计检验 =====
FDR_LEVEL = 0.05                                # 错误发现率控制在 5%

# ===== SPC 控制图 =====
BASELINE_SHARE = 0.30                           # 用前 30% 的合格品建立控制限（第一阶段）
STABLE_START = "2008-09-01"                     # p 图的稳定期：良率爬坡结束后的 4 个整周
STABLE_END = "2008-09-28"

# ===== 模型 =====
SEED = 42                                       # 随机种子，保证每次结果一样
TRAIN_SHARE = 0.70                              # 按时间切分时，前 70% 训练
WALK_START = 500                                # 滚动重训：从第 500 片开始预测
WALK_STEP = 50                                  # 每来 50 片新产品，重训一次
K_GRID = (10, 20, 40)                           # 候选：保留几个传感器
C_GRID = (0.01, 0.05, 0.20)                     # 候选：正则强度（越小越保守）

# ===== 成本假设（示例数字，换成工厂的真实成本即可）=====
COST_INSPECT = 10                               # 加检一片的成本
COST_ESCAPE = 200                               # 漏掉一片不良品的成本
