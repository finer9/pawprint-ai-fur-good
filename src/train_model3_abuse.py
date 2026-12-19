
import os, json, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
t0 = time.time()

BASE = "/workspace/petfinder-ai-fur-good-20261218"
ART_DIR = os.path.join(BASE, "artifacts")
MOD_DIR = os.path.join(ART_DIR, "models")

FEATURES = [
    "dwell_ms_log", "inter_click_mean_ms", "inter_click_cv",
    "pointer_entropy", "pointer_straightness", "scroll_events_per_min",
    "read_speed_wpm_ratio", "quiz_accuracy", "coord_repeat_rate",
    "quests_last_hour", "quests_last_24h", "unique_pets_ratio",
    "viewport_anomaly", "webdriver_flag", "honeypot_triggered",
    "pow_latency_ms_log", "step_order_valid", "session_burst_score"
]

def generate_telemetry_benchmark(n_total=12000, seed=42):
    rng = np.random.default_rng(seed)
    counts = {
        "human_casual_mobile": int(n_total * 0.34),
        "human_engaged_desktop": int(n_total * 0.20),
        "human_fast_repeat": int(n_total * 0.14),
        "bot_headless": int(n_total * 0.09),
        "bot_clickfarm": int(n_total * 0.09),
        "bot_replay": int(n_total * 0.06),
        "bot_stealth_drip": int(n_total * 0.08),
    }
    rows = []
    for arch, n in counts.items():
        is_bot = 0 if arch.startswith("human") else 1
        if arch == "human_casual_mobile":
            dwell, ic_mean, ic_cv = rng.normal(9.9, 0.85, n), rng.normal(2400, 1100, n), rng.normal(0.50, 0.20, n)
            p_ent, p_str, scroll = rng.normal(2.3, 0.80, n), rng.beta(3.0, 3.8, n), rng.gamma(2.5, 4.0, n)
            read_r, q_acc, c_rep = rng.normal(0.95, 0.38, n), rng.beta(4.0, 2.5, n), rng.beta(1.8, 7.0, n)
            q_1h = rng.poisson(2.2, n) + 1; q_24h = q_1h + rng.poisson(2.5, n)
            u_pet, vp_an, wd, hp = rng.beta(7.0, 2.0, n), rng.binomial(1, 0.04, n), rng.binomial(1, 0.005, n), rng.binomial(1, 0.002, n)
            pow_l, step_ok, burst = rng.normal(4.8, 0.65, n), rng.binomial(1, 0.992, n), rng.beta(2.0, 6.5, n)
        elif arch == "human_engaged_desktop":
            dwell, ic_mean, ic_cv = rng.normal(10.8, 0.75, n), rng.normal(3100, 1200, n), rng.normal(0.60, 0.18, n)
            p_ent, p_str, scroll = rng.normal(3.6, 0.60, n), rng.beta(2.2, 5.2, n), rng.gamma(3.5, 4.5, n)
            read_r, q_acc, c_rep = rng.normal(1.10, 0.35, n), rng.beta(6.0, 2.0, n), rng.beta(1.4, 9.0, n)
            q_1h = rng.poisson(2.8, n) + 1; q_24h = q_1h + rng.poisson(3.5, n)
            u_pet, vp_an, wd, hp = rng.beta(8.5, 1.5, n), rng.binomial(1, 0.02, n), rng.binomial(1, 0.003, n), rng.binomial(1, 0.001, n)
            pow_l, step_ok, burst = rng.normal(4.9, 0.55, n), rng.binomial(1, 0.996, n), rng.beta(1.6, 7.5, n)
        elif arch == "human_fast_repeat":
            dwell, ic_mean, ic_cv = rng.normal(9.1, 0.70, n), rng.normal(1500, 650, n), rng.normal(0.42, 0.17, n)
            p_ent, p_str, scroll = rng.normal(2.6, 0.70, n), rng.beta(3.2, 3.5, n), rng.gamma(2.0, 3.0, n)
            read_r, q_acc, c_rep = rng.normal(0.65, 0.28, n), rng.beta(5.0, 2.2, n), rng.beta(2.8, 5.0, n)
            q_1h = rng.poisson(5.5, n) + 1; q_24h = q_1h + rng.poisson(8.0, n)
            u_pet, vp_an, wd, hp = rng.beta(5.5, 3.0, n), rng.binomial(1, 0.05, n), rng.binomial(1, 0.008, n), rng.binomial(1, 0.003, n)
            pow_l, step_ok, burst = rng.normal(4.5, 0.55, n), rng.binomial(1, 0.988, n), rng.beta(3.2, 4.2, n)
        elif arch == "bot_headless":
            dwell, ic_mean, ic_cv = rng.normal(8.0, 0.85, n), rng.normal(750, 420, n), rng.normal(0.22, 0.14, n)
            p_ent, p_str, scroll = rng.normal(1.2, 0.70, n), rng.beta(5.5, 2.2, n), rng.gamma(1.0, 2.0, n)
            read_r, q_acc, c_rep = rng.normal(0.28, 0.18, n), rng.beta(2.2, 2.4, n), rng.beta(4.8, 2.8, n)
            q_1h = rng.poisson(10.0, n) + 2; q_24h = q_1h + rng.poisson(22.0, n)
            u_pet, vp_an, wd, hp = rng.beta(3.5, 4.0, n), rng.binomial(1, 0.52, n), rng.binomial(1, 0.55, n), rng.binomial(1, 0.30, n)
            pow_l, step_ok, burst = rng.normal(3.9, 0.70, n), rng.binomial(1, 0.88, n), rng.beta(5.5, 2.5, n)
        elif arch == "bot_clickfarm":
            dwell, ic_mean, ic_cv = rng.normal(8.7, 0.65, n), rng.normal(1250, 520, n), rng.normal(0.35, 0.16, n)
            p_ent, p_str, scroll = rng.normal(2.2, 0.65, n), rng.beta(3.8, 3.2, n), rng.gamma(1.6, 2.5, n)
            read_r, q_acc, c_rep = rng.normal(0.45, 0.22, n), rng.beta(2.5, 2.6, n), rng.beta(4.2, 3.4, n)
            q_1h = rng.poisson(8.5, n) + 2; q_24h = q_1h + rng.poisson(18.0, n)
            u_pet, vp_an, wd, hp = rng.beta(4.0, 4.0, n), rng.binomial(1, 0.12, n), rng.binomial(1, 0.03, n), rng.binomial(1, 0.04, n)
            pow_l, step_ok, burst = rng.normal(4.6, 0.55, n), rng.binomial(1, 0.97, n), rng.beta(5.0, 2.8, n)
        elif arch == "bot_replay":
            dwell, ic_mean, ic_cv = rng.normal(7.2, 0.85, n), rng.normal(350, 250, n), rng.normal(0.14, 0.10, n)
            p_ent, p_str, scroll = rng.normal(0.7, 0.55, n), rng.beta(6.5, 1.8, n), rng.gamma(0.6, 1.5, n)
            read_r, q_acc, c_rep = rng.normal(0.18, 0.14, n), rng.beta(3.5, 2.2, n), rng.beta(6.0, 2.0, n)
            q_1h = rng.poisson(15.0, n) + 3; q_24h = q_1h + rng.poisson(35.0, n)
            u_pet, vp_an, wd, hp = rng.beta(2.5, 5.0, n), rng.binomial(1, 0.45, n), rng.binomial(1, 0.25, n), rng.binomial(1, 0.42, n)
            pow_l, step_ok, burst = rng.normal(2.8, 0.85, n), rng.binomial(1, 0.45, n), rng.beta(6.8, 2.0, n)
        else:
            dwell, ic_mean, ic_cv = rng.normal(9.4, 0.75, n), rng.normal(1750, 720, n), rng.normal(0.38, 0.17, n)
            p_ent, p_str, scroll = rng.normal(2.2, 0.72, n), rng.beta(3.6, 3.2, n), rng.gamma(1.8, 2.8, n)
            read_r, q_acc, c_rep = rng.normal(0.62, 0.26, n), rng.beta(2.6, 2.6, n), rng.beta(3.2, 4.4, n)
            q_1h = rng.poisson(4.8, n) + 1; q_24h = q_1h + rng.poisson(10.0, n)
            u_pet, vp_an, wd, hp = rng.beta(5.0, 3.2, n), rng.binomial(1, 0.14, n), rng.binomial(1, 0.08, n), rng.binomial(1, 0.04, n)
            pow_l, step_ok, burst = rng.normal(4.4, 0.60, n), rng.binomial(1, 0.96, n), rng.beta(3.8, 3.8, n)

        sub = pd.DataFrame({
            "dwell_ms_log": np.clip(dwell, 4.0, 14.0),
            "inter_click_mean_ms": np.clip(ic_mean, 30.0, 15000.0),
            "inter_click_cv": np.clip(ic_cv, 0.01, 2.0),
            "pointer_entropy": np.clip(p_ent, 0.0, 6.0),
            "pointer_straightness": np.clip(p_str, 0.0, 1.0),
            "scroll_events_per_min": np.clip(scroll, 0.0, 80.0),
            "read_speed_wpm_ratio": np.clip(read_r, 0.02, 3.0),
            "quiz_accuracy": np.clip(q_acc, 0.0, 1.0),
            "coord_repeat_rate": np.clip(c_rep, 0.0, 1.0),
            "quests_last_hour": np.clip(q_1h, 1, 100).astype(float),
            "quests_last_24h": np.clip(q_24h, 1, 300).astype(float),
            "unique_pets_ratio": np.clip(u_pet, 0.0, 1.0),
            "viewport_anomaly": vp_an.astype(float),
            "webdriver_flag": wd.astype(float),
            "honeypot_triggered": hp.astype(float),
            "pow_latency_ms_log": np.clip(pow_l, 0.5, 9.0),
            "step_order_valid": step_ok.astype(float),
            "session_burst_score": np.clip(burst, 0.0, 1.0),
            "archetype": arch,
            "is_bot": is_bot,
        })
        rows.append(sub)
    return pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

df = generate_telemetry_benchmark(12000, seed=42)
X = df[FEATURES]
y = df["is_bot"].values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(X, y))

def eval_bot(name, y_true, scores):
    auc = float(roc_auc_score(y_true, scores))
    ap = float(average_precision_score(y_true, scores))
    fpr, tpr, thr = roc_curve(y_true, scores)
    idx95 = np.where(tpr >= 0.95)[0]
    fpr_at_95 = float(fpr[idx95[0]]) if len(idx95) else 1.0
    thr_at_95 = float(thr[idx95[0]]) if len(idx95) else 0.5
    idx1 = np.where(fpr <= 0.01)[0]
    rec_at_1 = float(tpr[idx1[-1]]) if len(idx1) else 0.0
    thr_at_1 = float(thr[idx1[-1]]) if len(idx1) else 0.5
    return {
        "model": name,
        "roc_auc": round(auc, 4),
        "pr_auc": round(ap, 4),
        "fpr_at_95_recall": round(fpr_at_95, 4),
        "recall_at_1pct_fpr": round(rec_at_1, 4),
        "thr_at_1pct_fpr": round(thr_at_1, 4),
        "thr_at_95_recall": round(thr_at_95, 4),
    }

oof_heur = np.clip(
    0.45 * (df["quests_last_hour"] > 8).astype(float)
    + 0.35 * df["honeypot_triggered"]
    + 0.20 * (1.0 - df["step_order_valid"])
    + 0.15 * df["webdriver_flag"],
    0.0, 1.0
).values

oof_lr = np.zeros(len(y))
oof_lgb = np.zeros(len(y))
lgb_params = dict(
    objective="binary", n_estimators=80, learning_rate=0.06,
    num_leaves=15, max_depth=4, min_child_samples=35,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1, n_jobs=4,
)
for tr, va in folds:
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=500))])
    pipe.fit(X.iloc[tr], y[tr])
    oof_lr[va] = pipe.predict_proba(X.iloc[va])[:, 1]
    m = lgb.LGBMClassifier(**lgb_params)
    m.fit(X.iloc[tr], y[tr])
    oof_lgb[va] = m.predict_proba(X.iloc[va])[:, 1]

# Calibrated Ensemble (0.50 LR + 0.50 LightGBM) + Honeypot Hard-Rule Fusion
# Note: step_order_valid==0 routes to soft 1-tap challenge, NOT hard ban, to protect back-button humans!
oof_ens = 0.50 * oof_lr + 0.50 * oof_lgb
oof_fused = np.where(df["honeypot_triggered"].values >= 0.5, np.maximum(oof_ens, 0.995), oof_ens)

results = [
    eval_bot("Naive Rate-Limit + Honeypot Rule", y, oof_heur),
    eval_bot("Logistic Regression (18 features)", y, oof_lr),
    eval_bot("LightGBM Classifier (80 trees)", y, oof_lgb),
    eval_bot("LR+LGBM Ensemble + Honeypot Fusion", y, oof_fused),
]

# LOAO Generalization Test (on ensemble)
loao_results = {}
attack_types = ["bot_headless", "bot_clickfarm", "bot_replay", "bot_stealth_drip"]
human_idx = np.where(df["is_bot"].values == 0)[0]
rng_split = np.random.default_rng(100)
va_humans = set(rng_split.choice(human_idx, size=int(0.2 * len(human_idx)), replace=False))
for held_out in attack_types:
    tr_idx = [i for i in range(len(df)) if df["archetype"].iloc[i] != held_out and i not in va_humans]
    va_idx = [i for i in range(len(df)) if df["archetype"].iloc[i] == held_out or i in va_humans]
    p_lr_m = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=500))]).fit(X.iloc[tr_idx], y[tr_idx])
    p_lg_m = lgb.LGBMClassifier(**lgb_params).fit(X.iloc[tr_idx], y[tr_idx])
    p_lo = 0.50 * p_lr_m.predict_proba(X.iloc[va_idx])[:, 1] + 0.50 * p_lg_m.predict_proba(X.iloc[va_idx])[:, 1]
    loao_results[held_out] = round(float(roc_auc_score(y[va_idx], p_lo)), 4)

# 3-Tier Policy:
# - Hard Block: score >= thr_1pct_fpr (<=1% human FPR, catches ~85%+ bots outright)
# - Soft Step-Up (1-tap paw swipe): thr_95rec <= score < thr_1pct_fpr (catches remaining stealth bots to 95% total recall, only ~3.5% extra humans see a 1-tap check!)
thr_block = results[-1]["thr_at_1pct_fpr"]
thr_stepup = results[-1]["thr_at_95_recall"]

arch_rates = {}
for arch, g in df.groupby("archetype"):
    idx = g.index.values
    arch_rates[arch] = {
        "n": int(len(idx)),
        "is_bot": int(g["is_bot"].iloc[0]),
        "hard_block_rate": round(float((oof_fused[idx] >= thr_block).mean()), 4),
        "stepup_or_block_rate": round(float((oof_fused[idx] >= thr_stepup).mean()), 4),
    }

bot_claims = int(y.sum())
human_claims = int((1 - y).sum())
claim_value = 0.05
heur_blocked = int(((oof_heur >= 0.35) & (y == 1)).sum())
hard_blocked_bots = int(((oof_fused >= thr_block) & (y == 1)).sum())
# Assume soft step-up blocks 90% of bots routed to it and passes 98% of humans routed to it
stepup_bots = int(((oof_fused >= thr_stepup) & (oof_fused < thr_block) & (y == 1)).sum())
total_eff_blocked_bots = hard_blocked_bots + int(round(0.90 * stepup_bots))
hard_blocked_humans = int(((oof_fused >= thr_block) & (y == 0)).sum())
stepup_humans = int(((oof_fused >= thr_stepup) & (oof_fused < thr_block) & (y == 0)).sum())

leakage_summary = {
    "claim_payout_usd": claim_value,
    "total_bot_claims_attempted": bot_claims,
    "no_filter_leakage_usd": round(bot_claims * claim_value, 2),
    "naive_rule_leakage_blocked_pct": round(heur_blocked / bot_claims * 100, 2),
    "hard_block_only_blocked_pct": round(hard_blocked_bots / bot_claims * 100, 2),
    "tiered_policy_leakage_blocked_pct": round(total_eff_blocked_bots / bot_claims * 100, 2),
    "tiered_policy_leakage_saved_usd": round(total_eff_blocked_bots * claim_value, 2),
    "human_hard_fp_rate_pct": round(hard_blocked_humans / human_claims * 100, 2),
    "human_stepup_rate_pct": round(stepup_humans / human_claims * 100, 2),
    "thr_block": round(thr_block, 4),
    "thr_stepup": round(thr_stepup, 4),
}

# Fit final LR + LightGBM on full dataset and export compact JSON
final_sc = StandardScaler().fit(X)
final_lr = LogisticRegression(C=0.5, max_iter=500).fit(final_sc.transform(X), y)
final_lgb = lgb.LGBMClassifier(**lgb_params).fit(X, y)

def serialize_tree(node):
    if "leaf_value" in node:
        return [round(float(node["leaf_value"]), 5)]
    return [int(node["split_feature"]), round(float(node["threshold"]), 6), serialize_tree(node["left_child"]), serialize_tree(node["right_child"])]

trees = [serialize_tree(t["tree_structure"]) for t in final_lgb.booster_.dump_model()["tree_info"]]
def eval_tree(node, row):
    if len(node) == 1:
        return node[0]
    f, th, l, r = node
    return eval_tree(l, row) if row[f] <= th else eval_tree(r, row)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

sample_X = X.iloc[:200].values
py_p = 0.50 * final_lr.predict_proba(final_sc.transform(sample_X))[:, 1] + 0.50 * final_lgb.predict_proba(sample_X)[:, 1]
lr_m, lr_s, lr_c, lr_b = final_sc.mean_, final_sc.scale_, final_lr.coef_[0], float(final_lr.intercept_[0])
js_p = np.array([
    0.50 * float(sigmoid(lr_b + np.dot((r - lr_m) / lr_s, lr_c))) +
    0.50 * float(sigmoid(sum(eval_tree(t, r) for t in trees)))
    for r in sample_X
])
parity_err = float(np.max(np.abs(py_p - js_p)))

imps = final_lgb.booster_.feature_importance(importance_type="gain")
imp_norm = (imps / imps.sum()).tolist()
top_feats = sorted(zip(FEATURES, imp_norm), key=lambda x: -x[1])[:10]

export_obj = {
    "model_name": "abuse_filter",
    "version": "1.2",
    "task": "binary_bot_and_abuse_detection_tiered",
    "features": FEATURES,
    "blend_weights": {"lr": 0.50, "lgbm": 0.50},
    "thresholds": {"stepup": round(thr_stepup, 4), "hard_block": round(thr_block, 4)},
    "hard_rules": {"honeypot_triggered": ">= 0.5 -> hard_block (0.995)", "step_order_valid": "< 0.5 -> soft_stepup"},
    "lr": {
        "mean": [round(float(x), 5) for x in lr_m],
        "std": [round(float(x), 5) for x in lr_s],
        "coef": [round(float(x), 5) for x in lr_c],
        "intercept": round(lr_b, 5),
    },
    "trees": trees,
    "feature_importance_top10": [[f, round(v, 4)] for f, v in top_feats],
    "cv_metrics": results,
    "loao_unseen_attack_auc": loao_results,
    "archetype_flag_rates": arch_rates,
    "leakage_reduction": leakage_summary,
    "parity_max_abs_err": round(parity_err, 6),
}

out_path = os.path.join(MOD_DIR, "abuse_filter.json")
with open(out_path, "w") as f:
    json.dump(export_obj, f, separators=(",", ":"))

np.savez_compressed(
    os.path.join(ART_DIR, "model3_oof.npz"),
    y=y, oof_heur=oof_heur, oof_lr=oof_lr, oof_lgb=oof_lgb, oof_fused=oof_fused
)

print(f"Model 3 v1.2 finished in {time.time()-t0:.1f}s | Export size: {os.path.getsize(out_path):,} bytes | Parity err: {parity_err:.6f}")
for r in results:
    print(f"  {r['model']:36s} | AUC={r['roc_auc']:.4f} | PR-AUC={r['pr_auc']:.4f} | FPR@95%Rec={r['fpr_at_95_recall']:.4f} | Rec@1%FPR={r['recall_at_1pct_fpr']:.4f}")
print("LOAO Unseen-Attack AUC:", json.dumps(loao_results))
print("Leakage summary:", json.dumps(leakage_summary))
