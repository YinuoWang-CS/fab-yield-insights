-- 星型模型（star schema）：中间是事实表，四周是维度表
-- 事实表 fact_ 存「发生了什么」，维度表 dim_ 存「从什么角度看」

DROP TABLE IF EXISTS fact_measurement;
DROP TABLE IF EXISTS fact_wafer;
DROP TABLE IF EXISTS dim_sensor;
DROP TABLE IF EXISTS dim_date;

-- 日期维度：一天一行
CREATE TABLE dim_date (
    date_key    INTEGER PRIMARY KEY,   -- 例如 20080719，整数比日期更适合做关联键
    full_date   DATE    NOT NULL,
    year_month  VARCHAR NOT NULL,      -- 例如 2008-07
    week_start  DATE    NOT NULL,      -- 这一周的星期一
    weekday     INTEGER NOT NULL,      -- 1 = 星期一，7 = 星期日
    is_weekend  BOOLEAN NOT NULL
);

-- 传感器维度：一个传感器一行，包括被剔除的，方便追查原因
CREATE TABLE dim_sensor (
    sensor        VARCHAR PRIMARY KEY, -- 例如 S059
    missing_rate  DOUBLE  NOT NULL,
    n_unique      INTEGER NOT NULL,
    status        VARCHAR NOT NULL     -- 保留 / 剔除：原因
);

-- 事实表 1：一片产品一行
CREATE TABLE fact_wafer (
    wafer_id   INTEGER   PRIMARY KEY,  -- 按生产顺序编号
    tested_at  TIMESTAMP NOT NULL,
    date_key   INTEGER   NOT NULL REFERENCES dim_date (date_key),
    shift      VARCHAR   NOT NULL,     -- 早班 / 中班 / 夜班
    is_fail    INTEGER   NOT NULL CHECK (is_fail IN (0, 1))
);

-- 事实表 2：一片产品 × 一个传感器 = 一行（长表）
CREATE TABLE fact_measurement (
    wafer_id  INTEGER NOT NULL REFERENCES fact_wafer (wafer_id),
    sensor    VARCHAR NOT NULL REFERENCES dim_sensor (sensor),
    value     DOUBLE  NOT NULL,        -- 缺失值不存，省空间，也避免误当成 0
    PRIMARY KEY (wafer_id, sensor)
);
