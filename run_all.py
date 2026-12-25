"""一条命令跑完整个项目：python run_all.py（大约 4–6 分钟，主要花在第 7 步滚动重训）"""
import importlib
import time

STEPS = ["step1_load", "step2_clean", "step3_build_db", "step4_sql_analysis", "step5_key_sensors",
         "step6_spc", "step7_model", "step8_figures", "step9_export_powerbi"]


def run() -> None:
    for name in STEPS:
        start = time.time()
        print(f"\n===== {name} =====")
        module = importlib.import_module(f"src.{name}")
        # 第 1 步只负责读取和检查，没有单独的 main
        module.main() if hasattr(module, "main") else module.load_raw()
        print(f"（用时 {time.time() - start:.1f} 秒）")
    print("\n全部完成。结果在 outputs/ 和 figures/，Power BI 数据在 powerbi/data/")


if __name__ == "__main__":
    run()
