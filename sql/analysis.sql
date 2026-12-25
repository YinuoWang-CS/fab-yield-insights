-- 10 个业务问题。每条查询上面的 name 就是输出文件名

-- name: q01_overview
-- 问题 1：整体情况怎么样？
SELECT
    COUNT(*)                                        AS wafers,
    SUM(is_fail)::INT                               AS fails,
    ROUND(100.0 * (1 - AVG(is_fail)), 2)            AS yield_pct,       -- 良率 = 1 - 不良率
    MIN(tested_at)                                  AS first_test,
    MAX(tested_at)                                  AS last_test,
    COUNT(DISTINCT date_key)                        AS production_days
FROM fact_wafer;

-- name: q02_monthly_yield
-- 问题 2：每个月良率怎么变？和上个月比呢？
WITH monthly AS (
    SELECT d.year_month,
           COUNT(*)                             AS wafers,
           SUM(w.is_fail)::INT                  AS fails,
           100.0 * (1 - AVG(w.is_fail))         AS yield_pct
    FROM fact_wafer w
    JOIN dim_date d USING (date_key)
    GROUP BY d.year_month
)
SELECT year_month, wafers, fails,
       ROUND(yield_pct, 2)                                                    AS yield_pct,
       ROUND(yield_pct - LAG(yield_pct) OVER (ORDER BY year_month), 2)        AS change_pp   -- 和上月差几个百分点
FROM monthly
ORDER BY year_month;

-- name: q03_weekly_yield
-- 问题 3：每周的不良率，加上到目前为止的累计良率
WITH weekly AS (
    SELECT d.week_start, COUNT(*) AS wafers, SUM(w.is_fail)::INT AS fails
    FROM fact_wafer w
    JOIN dim_date d USING (date_key)
    GROUP BY d.week_start
)
SELECT week_start, wafers, fails,
       ROUND(100.0 * fails / wafers, 2)                                       AS fail_rate_pct,
       ROUND(100.0 * (1 - SUM(fails)  OVER (ORDER BY week_start) * 1.0
                        / SUM(wafers) OVER (ORDER BY week_start)), 2)         AS cumulative_yield_pct
FROM weekly
ORDER BY week_start;

-- name: q04_daily_moving_average
-- 问题 4：每天产量差很多（1 到 62 片），单日良率跳动大。用 7 天移动平均看趋势
WITH daily AS (
    SELECT d.full_date, COUNT(w.wafer_id) AS wafers, COALESCE(SUM(w.is_fail), 0)::INT AS fails
    FROM dim_date d
    LEFT JOIN fact_wafer w USING (date_key)     -- LEFT JOIN：没生产的日子也保留
    GROUP BY d.full_date
)
SELECT full_date, wafers, fails,
       -- 先把 7 天的数量加起来再相除，而不是把 7 个比例取平均，否则 1 片的日子和 62 片的日子权重一样
       ROUND(100.0 * SUM(fails)  OVER last7
                   / NULLIF(SUM(wafers) OVER last7, 0), 2)                    AS fail_rate_7d_pct
FROM daily
WINDOW last7 AS (ORDER BY full_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)
ORDER BY full_date;

-- name: q05_shift_weekday
-- 问题 5：不良率和班次、星期几有没有关系？
SELECT w.shift, d.weekday,
       COUNT(*)                                  AS wafers,
       SUM(w.is_fail)::INT                       AS fails,
       ROUND(100.0 * AVG(w.is_fail), 2)          AS fail_rate_pct
FROM fact_wafer w
JOIN dim_date d USING (date_key)
GROUP BY w.shift, d.weekday
ORDER BY w.shift, d.weekday;

-- name: q06_longest_good_runs
-- 问题 6：最长连续多少片没有不良？（经典的「断点和连续段」问题 gaps and islands）
WITH marked AS (
    -- 每遇到一片不良，编号加 1。两片不良之间的合格品，编号都一样，就成了一组
    SELECT wafer_id, tested_at, is_fail,
           (SUM(is_fail) OVER (ORDER BY wafer_id))::INT AS run_id
    FROM fact_wafer
)
SELECT run_id,
       COUNT(*)             AS good_wafers,
       MIN(tested_at)       AS run_start,
       MAX(tested_at)       AS run_end
FROM marked
WHERE is_fail = 0
GROUP BY run_id
ORDER BY good_wafers DESC
LIMIT 5;

-- name: q07_fail_clusters
-- 问题 7：不良是不是扎堆出现？看一片不良之后，下一片还不良的概率
WITH seq AS (
    SELECT is_fail, LAG(is_fail) OVER (ORDER BY wafer_id) AS prev_fail
    FROM fact_wafer
)
SELECT CASE prev_fail WHEN 1 THEN '上一片不良' ELSE '上一片合格' END AS situation,
       COUNT(*)                                 AS wafers,
       SUM(is_fail)::INT                        AS fails,
       ROUND(100.0 * AVG(is_fail), 2)           AS fail_rate_pct
FROM seq
WHERE prev_fail IS NOT NULL
GROUP BY prev_fail
ORDER BY prev_fail DESC;

-- name: q08_sensor_gap
-- 问题 8：哪些传感器在合格品和不良品之间差得最多？（用标准差做单位，不同传感器才能比）
WITH s AS (
    SELECT m.sensor,
           AVG(m.value) FILTER (WHERE w.is_fail = 1)   AS mean_fail,
           AVG(m.value) FILTER (WHERE w.is_fail = 0)   AS mean_pass,
           STDDEV_SAMP(m.value)                        AS sd,
           COUNT(*)                                    AS n
    FROM fact_measurement m
    JOIN fact_wafer w USING (wafer_id)
    GROUP BY m.sensor
)
SELECT sensor, n,
       ROUND(mean_pass, 4)                             AS mean_pass,
       ROUND(mean_fail, 4)                             AS mean_fail,
       ROUND((mean_fail - mean_pass) / NULLIF(sd, 0), 3) AS gap_in_sd,
       RANK() OVER (ORDER BY ABS((mean_fail - mean_pass) / NULLIF(sd, 0)) DESC) AS gap_rank
FROM s
QUALIFY gap_rank <= 20                                 -- QUALIFY：直接过滤窗口函数的结果
ORDER BY gap_rank;

-- name: q09_missing_vs_fail
-- 问题 9：某个传感器「没读到数」，和不良有没有关系？
WITH holes AS (
    SELECT s.sensor, w.wafer_id, w.is_fail,
           (m.value IS NULL) AS is_missing
    FROM dim_sensor s
    CROSS JOIN fact_wafer w                            -- 先列出所有「应该有」的组合
    LEFT JOIN fact_measurement m USING (sensor, wafer_id)
    WHERE s.status = '保留' AND s.missing_rate BETWEEN 0.05 AND 0.5
)
SELECT sensor,
       SUM(is_missing::INT)::INT                                        AS missing_wafers,
       ROUND(100.0 * AVG(is_fail) FILTER (WHERE is_missing), 2)         AS fail_rate_when_missing,
       ROUND(100.0 * AVG(is_fail) FILTER (WHERE NOT is_missing), 2)     AS fail_rate_when_present
FROM holes
GROUP BY sensor
ORDER BY ABS(fail_rate_when_missing - fail_rate_when_present) DESC, sensor
LIMIT 10;

-- name: q10_sensor_health
-- 问题 10：590 个传感器里，有多少是有用的？
SELECT status, COUNT(*) AS sensors,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct
FROM dim_sensor
GROUP BY status
ORDER BY sensors DESC;
