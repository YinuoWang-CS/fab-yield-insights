"""第 7 步：能不能提前挑出高风险产品？

分两部分：

第一部分：怎么评估才诚实。同样的模型，用三种方式评估：
A. 随机 5 折：打乱顺序随机切分。教程里最常见，但会让模型看到「未来」
B. 时间切分：前 70% 训练，后 30% 测试。模型训练一次，之后不再更新
C. 滚动重训：每来 50 片新产品，就用之前的全部数据重训一次。最接近真实上线的情况

第二部分：怎么让它更有用。SQL 第 7 题发现「不良会扎堆」，
于是把「最近有没有出过不良」做成 3 个新特征，三个模型都试一次，再和一条不用模型的简单规则比较。
"""
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.stats_utils import bootstrap_auc_ci

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------- 三个候选模型
def logistic() -> GridSearchCV:
    """逻辑回归。填缺失、标准化、选传感器都放在 Pipeline 里，只用训练数据计算，防止数据泄漏。"""
    pipe = Pipeline([
        ("fill", SimpleImputer(strategy="median")),             # 缺失值用中位数填
        ("same", VarianceThreshold()),                          # 去掉在训练数据里不变化的列
        ("scale", StandardScaler()),                            # 统一单位
        ("pick", SelectKBest(f_classif)),                       # 只留最有用的 k 个传感器
        ("lr", LogisticRegression(class_weight="balanced", max_iter=2000)),  # 不良品少，自动加大权重
    ])
    grid = {"pick__k": config.K_GRID, "lr__C": config.C_GRID}
    # 参数也按时间顺序选：永远用过去预测未来
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=TimeSeriesSplit(4), n_jobs=2)


def forest() -> Pipeline:
    return Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced_subsample",
                                      n_jobs=2, random_state=config.SEED)),
    ])


def boosting() -> lgb.LGBMClassifier:
    """LightGBM 自己会处理缺失值。树很小、每次只看 30% 的传感器，防止过拟合。"""
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=30,
                              colsample_bytree=0.3, subsample=0.8, subsample_freq=1, scale_pos_weight=10,
                              random_state=config.SEED, n_jobs=2, verbose=-1)


MODELS = {"逻辑回归": logistic, "随机森林": forest, "LightGBM": boosting}


# ---------------------------------------------------------------- 三种评估方式
def eval_random(make, x, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    return np.arange(len(y)), cross_val_predict(make(), x, y, cv=cv, method="predict_proba")[:, 1]


def eval_time(make, x, y):
    cut = int(len(y) * config.TRAIN_SHARE)
    model = make().fit(x.iloc[:cut], y[:cut])
    return np.arange(cut, len(y)), model.predict_proba(x.iloc[cut:])[:, 1]


def eval_walk(make, x, y):
    scores = []
    for a in range(config.WALK_START, len(y), config.WALK_STEP):
        b = min(a + config.WALK_STEP, len(y))
        model = make().fit(x.iloc[:a], y[:a])                   # 只用第 a 片之前的数据
        scores.append(model.predict_proba(x.iloc[a:b])[:, 1])   # 预测接下来的 50 片
    return np.arange(config.WALK_START, len(y)), np.concatenate(scores)


PROTOCOLS = {"A 随机 5 折": eval_random, "B 时间切分": eval_time, "C 滚动重训": eval_walk}


# ---------------------------------------------------------------- 业务角度
def gain_table(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """按风险从高到低检查，检查前 x% 的产品，能抓到多少不良品？"""
    order = np.argsort(-score, kind="stable")
    hit = y[order].cumsum()
    rows = []
    for share in np.arange(0.05, 1.0001, 0.05):
        n = int(round(len(y) * share))
        caught = int(hit[n - 1])
        rows.append({
            "inspect_share": round(float(share), 2), "inspected": n, "caught": caught,
            "caught_share": caught / y.sum(),
            "lift": (caught / y.sum()) / share,                 # 比随便抽查好几倍
            "cost": n * config.COST_INSPECT + (int(y.sum()) - caught) * config.COST_ESCAPE,
        })
    return pd.DataFrame(rows)


def history_features(y: np.ndarray, delay: int = 0) -> pd.DataFrame:
    """用「之前的检测结果」做 3 个特征。只看过去，不看当前这一片。

    delay：检测结果晚多少片才知道。0 表示上一片测完马上知道，这是最理想的情况。
    """
    past = pd.Series(y, dtype=float).shift(1 + delay)       # 往后移，保证看不到自己和还没出结果的
    position = pd.Series(np.arange(len(y)), dtype=float)
    last_fail = (position - 1 - delay).where(past == 1).ffill()
    return pd.DataFrame({
        "since_fail": (position - last_fail).fillna(100).clip(upper=100),   # 离上一片不良过了几片
        "fails_last_5": past.rolling(5, min_periods=1).sum().fillna(0),     # 最近 5 片有几片不良
        "fail_rate_last_50": past.rolling(50, min_periods=1).mean().fillna(0),  # 最近 50 片的不良率
    })


def rule_after_fail(y: np.ndarray, start: int, follow: int) -> dict:
    """不用模型的简单规则：出现一片不良后，加检接下来的 follow 片。"""
    flag = np.zeros(len(y), dtype=bool)
    for i in np.flatnonzero(y == 1):
        flag[i + 1:i + 1 + follow] = True
    f, t = flag[start:], y[start:]
    return {"follow": follow, "inspected": int(f.sum()), "inspect_share": float(f.mean()),
            "caught": int(t[f].sum()), "caught_share": float(t[f].sum() / t.sum())}


def paired_auc_gain(y: np.ndarray, new: np.ndarray, old: np.ndarray, times: int = 2000) -> dict:
    """新模型比旧模型的 AUC 高多少？用配对 bootstrap 给出 95% 置信区间。"""
    rng = np.random.default_rng(config.SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diff = []
    for _ in range(times):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diff.append(roc_auc_score(y[i], new[i]) - roc_auc_score(y[i], old[i]))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"gain": float(roc_auc_score(y, new) - roc_auc_score(y, old)), "low": float(lo), "high": float(hi)}


def score_row(protocol, model, features, y, score) -> dict:
    lo, hi = bootstrap_auc_ci(y, score)
    return {"protocol": protocol, "model": model, "features": features, "tested": len(y), "fails": int(y.sum()),
            "auc": roc_auc_score(y, score), "auc_low": lo, "auc_high": hi,
            "pr_auc": average_precision_score(y, score), "base_rate": float(y.mean())}


def main() -> None:
    table = pd.read_parquet(config.PROCESSED / "wafers.parquet")
    y = table["is_fail"].to_numpy()
    x = table[[c for c in table.columns if c.startswith("S")]]

    # ---------- 第一部分：三种评估方式 × 三个模型，只用传感器 ----------
    rows, saved = [], {}
    for p_name, run in PROTOCOLS.items():
        for m_name, make in MODELS.items():
            idx, score = run(make, x, y)
            rows.append(score_row(p_name, m_name, "传感器", y[idx], score))
            saved[p_name, m_name] = (idx, score)
            print(f"{p_name:<8} {m_name:<9} AUC {rows[-1]['auc']:.3f} "
                  f"[{rows[-1]['auc_low']:.2f}, {rows[-1]['auc_high']:.2f}]", flush=True)

    # ---------- 第二部分：加上「最近有没有出过不良」 ----------
    idx, old = saved["C 滚动重训", "逻辑回归"]
    t = y[idx]
    finals = {}
    for delay in (0, 5, 10, 20):
        x2 = pd.concat([x, history_features(y, delay)], axis=1)
        _, finals[delay] = eval_walk(logistic, x2, y)
        name = "传感器 + 最近不良" + (f"（结果晚 {delay} 片）" if delay else "")
        rows.append(score_row("C 滚动重训", "逻辑回归", name, t, finals[delay]))
        print(f"{name:<24} AUC {rows[-1]['auc']:.3f} [{rows[-1]['auc_low']:.2f}, {rows[-1]['auc_high']:.2f}]", flush=True)
    # 另外两个模型也加上同样的特征，看看是不是只有逻辑回归用得好
    x2 = pd.concat([x, history_features(y)], axis=1)
    for m_name in ("随机森林", "LightGBM"):
        _, score = eval_walk(MODELS[m_name], x2, y)
        rows.append(score_row("C 滚动重训", m_name, "传感器 + 最近不良", t, score))
        print(f"{m_name}：传感器 + 最近不良  AUC {rows[-1]['auc']:.3f} "
              f"[{rows[-1]['auc_low']:.2f}, {rows[-1]['auc_high']:.2f}]", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(config.OUTPUTS / "model_results.csv", index=False, float_format="%.4f")
    gain_auc = paired_auc_gain(t, finals[0], old)

    # ---------- 业务角度：同样的检查量，谁抓到的不良更多 ----------
    g_old, g_new = gain_table(t, old), gain_table(t, finals[0])
    g_old.insert(0, "method", "模型：只用传感器")
    g_new.insert(0, "method", "模型：传感器 + 最近不良")
    gain = pd.concat([g_new, g_old])
    gain.to_csv(config.OUTPUTS / "inspection_gain.csv", index=False, float_format="%.4f")
    rules = pd.DataFrame([rule_after_fail(y, config.WALK_START, k) for k in (1, 3, 5, 10)])
    rules.to_csv(config.OUTPUTS / "rule_after_fail.csv", index=False, float_format="%.4f")
    table.iloc[idx][["wafer_id", "tested_at", "is_fail"]].assign(risk_score=finals[0]).to_csv(
        config.OUTPUTS / "risk_scores.csv", index=False, float_format="%.6f")

    best = g_new.loc[g_new["cost"].idxmin()]
    summary = {
        "tested": len(t), "fails": int(t.sum()), "auc_gain_vs_sensor_only": gain_auc,
        "cost_no_inspection": int(t.sum()) * config.COST_ESCAPE,
        "cost_inspect_all": len(t) * config.COST_INSPECT,
        "best_share": float(best["inspect_share"]), "best_cost": float(best["cost"]),
        "best_caught_share": float(best["caught_share"]),
    }
    (config.OUTPUTS / "model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(g_new.head(6).round(3).to_string(index=False))
    print(rules.round(3).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
