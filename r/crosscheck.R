# 用 R 把关键统计结果重新算一遍，和 Python 的结果对比
# 两种语言、两套代码算出一样的数字，说明结果可靠
# 运行：在项目根目录执行  Rscript r/crosscheck.R   （只用 R 自带的函数，不用装包）

wafers <- read.csv("data/processed/wafers.csv", check.names = FALSE)
py     <- read.csv("outputs/key_sensors.csv")
spc    <- read.csv("outputs/spc_sensor_summary.csv")

sensors <- grep("^S[0-9]+$", names(wafers), value = TRUE)
fail    <- wafers$is_fail == 1

# ---------- 1. Wilcoxon 检验（和 Mann-Whitney 是同一个检验）----------
p_value <- sapply(sensors, function(s) {
  # correct = TRUE：连续性校正，和 Python 的默认设置一致
  wilcox.test(wafers[fail, s], wafers[!fail, s], exact = FALSE, correct = TRUE)$p.value
})

# ---------- 2. BH 校正 ----------
q_value <- p.adjust(p_value, method = "BH")

r_result <- data.frame(sensor = sensors, p_r = p_value, q_r = q_value)
both <- merge(py[, c("sensor", "p", "q")], r_result, by = "sensor")
cat("传感器数：", nrow(both), "\n")
cat("p 值最大差距：", format(max(abs(both$p - both$p_r)), digits = 3), "\n")
cat("q 值最大差距：", format(max(abs(both$q - both$q_r)), digits = 3), "\n")
cat("q < 0.05 的个数：Python", sum(both$q < 0.05), "，R", sum(both$q_r < 0.05), "\n")

# ---------- 3. I-MR 控制限 ----------
cut <- floor(nrow(wafers) * 0.30)
base <- wafers[seq_len(cut), ]
base <- base[base$is_fail == 0, ]
limits <- do.call(rbind, lapply(spc$sensor, function(s) {
  x <- na.omit(base[[s]])
  sigma <- mean(abs(diff(x))) / 1.128            # 平均移动极差 / d2
  data.frame(sensor = s, cl_r = mean(x), ucl_r = mean(x) + 3 * sigma)
}))
check <- merge(spc[, c("sensor", "cl", "ucl")], limits, by = "sensor")
cat("控制上限最大差距：", format(max(abs(check$ucl - check$ucl_r)), digits = 3), "\n")

ok <- max(abs(both$q - both$q_r)) < 1e-4 && max(abs(check$ucl - check$ucl_r)) < 1e-6
write.csv(both, "outputs/r_crosscheck.csv", row.names = FALSE)
cat(if (ok) "结论：R 和 Python 的结果一致\n" else "结论：结果不一致，需要检查\n")
if (!ok) quit(status = 1)
