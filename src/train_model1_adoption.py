
import os, json, re, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings("ignore")
t0 = time.time()

BASE = "/workspace/petfinder-ai-fur-good-20261218"
AP_DIR = os.path.join(BASE, "data", "petfinder-adoption-prediction")
ART_DIR = os.path.join(BASE, "artifacts")
MOD_DIR = os.path.join(ART_DIR, "models")
os.makedirs(MOD_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(AP_DIR, "train", "train.csv"))
breeds = pd.read_csv(os.path.join(AP_DIR, "breed_labels.csv"))
y = (df["AdoptionSpeed"] == 4).astype(int).values
y_speed = df["AdoptionSpeed"].values
groups = df["RescuerID"].values

# Pure-breed lookup: Mixed Breed is BreedID 307 (Dog) or 266 (Cat Domestic Short Hair)
mixed_ids = set(breeds.loc[breeds["BreedName"].str.contains("Mixed|Domestic", case=False, na=False), "BreedID"].tolist())

# Lightweight client-computable text features (no external API needed!)
POS_WORDS = {"friendly", "playful", "sweet", "gentle", "loving", "cute", "healthy", "trained", "house", "good", "active", "affectionate", "calm", "happy", "smart", "loyal"}
URG_WORDS = {"urgent", "rescue", "stray", "abandoned", "shelter", "help", "save", "street", "dumped", "found", "injured", "sick", "blind", "disabled", "senior", "old"}

def extract_client_features(frame):
    X = pd.DataFrame(index=frame.index)
    X["Type_is_cat"] = (frame["Type"] == 2).astype(float)
    X["Age"] = frame["Age"].clip(0, 240).astype(float)
    X["Age_log1p"] = np.log1p(X["Age"])
    X["Is_baby"] = (frame["Age"] <= 3).astype(float)
    X["Is_senior"] = (frame["Age"] >= 36).astype(float)
    X["Breed1_is_mixed"] = frame["Breed1"].isin(mixed_ids).astype(float)
    X["Has_breed2"] = (frame["Breed2"] > 0).astype(float)
    X["Is_purebred_proxy"] = ((~frame["Breed1"].isin(mixed_ids)) & (frame["Breed2"] == 0)).astype(float)
    X["Gender_male"] = (frame["Gender"] == 1).astype(float)
    X["Gender_female"] = (frame["Gender"] == 2).astype(float)
    X["Gender_mixed"] = (frame["Gender"] == 3).astype(float)
    X["Color1_black"] = (frame["Color1"] == 1).astype(float)
    X["Color1_brown"] = (frame["Color1"] == 2).astype(float)
    X["Num_colors"] = (frame["Color1"] > 0).astype(int) + (frame["Color2"] > 0).astype(int) + (frame["Color3"] > 0).astype(int)
    X["MaturitySize"] = frame["MaturitySize"].astype(float)
    X["FurLength"] = frame["FurLength"].astype(float)
    X["Vaccinated_yes"] = (frame["Vaccinated"] == 1).astype(float)
    X["Vaccinated_unsure"] = (frame["Vaccinated"] == 3).astype(float)
    X["Dewormed_yes"] = (frame["Dewormed"] == 1).astype(float)
    X["Sterilized_yes"] = (frame["Sterilized"] == 1).astype(float)
    X["Sterilized_no"] = (frame["Sterilized"] == 2).astype(float)
    X["Health_issue"] = (frame["Health"] > 1).astype(float)
    X["Quantity"] = frame["Quantity"].clip(1, 20).astype(float)
    X["Is_group"] = (frame["Quantity"] > 1).astype(float)
    X["Fee"] = frame["Fee"].clip(0, 1000).astype(float)
    X["Fee_log1p"] = np.log1p(X["Fee"])
    X["Has_fee"] = (frame["Fee"] > 0).astype(float)
    X["PhotoAmt"] = frame["PhotoAmt"].clip(0, 30).astype(float)
    X["Has_no_photo"] = (frame["PhotoAmt"] == 0).astype(float)
    X["VideoAmt"] = frame["VideoAmt"].clip(0, 10).astype(float)
    X["Has_video"] = (frame["VideoAmt"] > 0).astype(float)
    X["State_Selangor"] = (frame["State"] == 41326).astype(float)
    X["State_KL"] = (frame["State"] == 41401).astype(float)
    X["State_Penang"] = (frame["State"] == 41327).astype(float)
    # Name features
    names = frame["Name"].fillna("").astype(str)
    X["Has_name"] = (names.str.strip().str.len() > 0).astype(float)
    X["Name_len"] = names.str.strip().str.len().clip(0, 40).astype(float)
    # Description text features (fast in JS!)
    desc = frame["Description"].fillna("").astype(str)
    X["Desc_char_len"] = np.log1p(desc.str.len().clip(0, 5000))
    words_list = desc.str.lower().apply(lambda s: re.findall(r"[a-z]+", s))
    X["Desc_word_count"] = np.log1p(words_list.apply(len).clip(0, 1000))
    X["Desc_pos_hits"] = words_list.apply(lambda ws: sum(1 for w in ws if w in POS_WORDS)).clip(0, 15).astype(float)
    X["Desc_urg_hits"] = words_list.apply(lambda ws: sum(1 for w in ws if w in URG_WORDS)).clip(0, 15).astype(float)
    X["Desc_excl_count"] = desc.str.count("!").clip(0, 10).astype(float)
    X["Desc_has_phone_or_contact"] = desc.str.contains(r"\b(?:01\d|whatsapp|sms|call|contact|pm|email)\b", case=False, regex=True).astype(float)
    # Interaction features
    X["Age_x_PhotoAmt"] = X["Age_log1p"] / (1.0 + X["PhotoAmt"])
    X["Medical_score"] = X["Vaccinated_yes"] + X["Dewormed_yes"] + X["Sterilized_yes"]
    return X

X_client = extract_client_features(df)
client_feature_names = list(X_client.columns)

# Server-side multimodal features (for ablation comparison: sentiment JSON + Vision metadata JSON + TF-IDF SVD)
sent_dir = os.path.join(AP_DIR, "train_sentiment")
meta_dir = os.path.join(AP_DIR, "train_metadata")

sent_score = np.zeros(len(df), dtype=float)
sent_mag = np.zeros(len(df), dtype=float)
sent_has = np.zeros(len(df), dtype=float)
meta_dom_score = np.zeros(len(df), dtype=float)
meta_dom_pix = np.zeros(len(df), dtype=float)
meta_crop_conf = np.zeros(len(df), dtype=float)
meta_top_lbl = np.zeros(len(df), dtype=float)

for i, pid in enumerate(df["PetID"].values):
    sp = os.path.join(sent_dir, f"{pid}.json")
    if os.path.exists(sp):
        try:
            d = json.load(open(sp))
            ds = d.get("documentSentiment", {})
            sent_score[i] = float(ds.get("score", 0.0))
            sent_mag[i] = float(ds.get("magnitude", 0.0))
            sent_has[i] = 1.0
        except Exception:
            pass
    mp = os.path.join(meta_dir, f"{pid}-1.json")
    if os.path.exists(mp):
        try:
            m = json.load(open(mp))
            cols = m.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
            if cols:
                meta_dom_score[i] = float(cols[0].get("score", 0.0))
                meta_dom_pix[i] = float(cols[0].get("pixelFraction", 0.0))
            crops = m.get("cropHintsAnnotation", {}).get("cropHints", [])
            if crops:
                meta_crop_conf[i] = float(crops[0].get("confidence", 0.0))
            lbls = m.get("labelAnnotations", [])
            if lbls:
                meta_top_lbl[i] = float(lbls[0].get("score", 0.0))
        except Exception:
            pass

# Rescuer frequency (computed strictly out-of-fold in CV? No, rescuer group is unseen in GroupKFold, so don't leak RescuerID!)
X_server_extra = pd.DataFrame({
    "Sent_score": sent_score,
    "Sent_mag": sent_mag,
    "Sent_has": sent_has,
    "Meta_dom_score": meta_dom_score,
    "Meta_dom_pix": meta_dom_pix,
    "Meta_crop_conf": meta_crop_conf,
    "Meta_top_lbl": meta_top_lbl,
}, index=df.index)

def ece_score(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i+1] if i < n_bins - 1 else y_prob <= bins[i+1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)

def top_k_metrics(y_true, y_prob, k_frac=0.20):
    n_k = int(len(y_true) * k_frac)
    idx = np.argsort(-y_prob)[:n_k]
    prec = float(y_true[idx].mean())
    rec = float(y_true[idx].sum() / y_true.sum())
    lift = float(prec / y_true.mean())
    return {"precision": round(prec, 4), "recall": round(rec, 4), "lift": round(lift, 3)}

def eval_oof(name, y_true, oof_prob):
    return {
        "model": name,
        "roc_auc": round(float(roc_auc_score(y_true, oof_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, oof_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, oof_prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(oof_prob, 1e-6, 1-1e-6))), 4),
        "ece": round(ece_score(y_true, oof_prob), 4),
        "top10": top_k_metrics(y_true, oof_prob, 0.10),
        "top20": top_k_metrics(y_true, oof_prob, 0.20),
    }

sgkf = StratifiedGroupKFold(n_splits=5)
folds = list(sgkf.split(X_client, y, groups))

# 1. Constant baseline
oof_const = np.zeros(len(y))
for tr, va in folds:
    oof_const[va] = y[tr].mean()

# 2. Simple baseline LR (Age + Type + Fee + PhotoAmt)
simple_cols = ["Age_log1p", "Type_is_cat", "Fee_log1p", "PhotoAmt"]
oof_lr_simple = np.zeros(len(y))
for tr, va in folds:
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500))])
    pipe.fit(X_client.iloc[tr][simple_cols], y[tr])
    oof_lr_simple[va] = pipe.predict_proba(X_client.iloc[va][simple_cols])[:, 1]

# 3. Full Client-Feature LR
oof_lr_full = np.zeros(len(y))
for tr, va in folds:
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=500))])
    pipe.fit(X_client.iloc[tr], y[tr])
    oof_lr_full[va] = pipe.predict_proba(X_client.iloc[va])[:, 1]

# 4. Compact Client-Side LightGBM (browser-deployable!) + Platt & Isotonic calibration
lgb_params = dict(
    objective="binary",
    n_estimators=100,
    learning_rate=0.05,
    num_leaves=15,
    max_depth=4,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    verbose=-1,
    n_jobs=4,
)
oof_lgb_client_raw = np.zeros(len(y))
oof_lgb_client_platt = np.zeros(len(y))
oof_lgb_client_iso = np.zeros(len(y))

for tr, va in folds:
    m = lgb.LGBMClassifier(**lgb_params)
    m.fit(X_client.iloc[tr], y[tr])
    p_va = m.predict_proba(X_client.iloc[va])[:, 1]
    oof_lgb_client_raw[va] = p_va
    # Inner calibration split to avoid leakage
    # Use 80/20 of tr for fit/cal
    tr_sub = tr[:int(0.8*len(tr))]
    cal_sub = tr[int(0.8*len(tr)):]
    m_cal = lgb.LGBMClassifier(**lgb_params)
    m_cal.fit(X_client.iloc[tr_sub], y[tr_sub])
    p_cal = m_cal.predict_proba(X_client.iloc[cal_sub])[:, 1]
    logit_cal = np.log(np.clip(p_cal, 1e-6, 1-1e-6) / (1 - np.clip(p_cal, 1e-6, 1-1e-6)))
    logit_va = np.log(np.clip(p_va, 1e-6, 1-1e-6) / (1 - np.clip(p_va, 1e-6, 1-1e-6)))
    platt = LogisticRegression(C=1e6)
    platt.fit(logit_cal.reshape(-1, 1), y[cal_sub])
    oof_lgb_client_platt[va] = platt.predict_proba(logit_va.reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_cal, y[cal_sub])
    oof_lgb_client_iso[va] = iso.predict(p_va)

# 5. Full Multimodal LightGBM (Client + Google Sentiment + Vision Metadata + TF-IDF SVD-16)
oof_lgb_multi = np.zeros(len(y))
desc_all = df["Description"].fillna("").astype(str).values
for tr, va in folds:
    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), min_df=5, stop_words="english")
    svd = TruncatedSVD(n_components=16, random_state=42)
    t_tr = svd.fit_transform(tfidf.fit_transform(desc_all[tr]))
    t_va = svd.transform(tfidf.transform(desc_all[va]))
    X_tr_m = np.hstack([X_client.iloc[tr].values, X_server_extra.iloc[tr].values, t_tr])
    X_va_m = np.hstack([X_client.iloc[va].values, X_server_extra.iloc[va].values, t_va])
    m = lgb.LGBMClassifier(**lgb_params)
    m.fit(X_tr_m, y[tr])
    oof_lgb_multi[va] = m.predict_proba(X_va_m)[:, 1]

# Also train expected adoption speed bucket regression (days proxy) on client features
days_map = {0: 0.5, 1: 4.0, 2: 19.0, 3: 60.0, 4: 120.0}
y_days = df["AdoptionSpeed"].map(days_map).values
oof_days = np.zeros(len(y))
for tr, va in folds:
    mr = lgb.LGBMRegressor(
        n_estimators=80, learning_rate=0.05, num_leaves=15, max_depth=4,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
        random_state=42, verbose=-1, n_jobs=4
    )
    mr.fit(X_client.iloc[tr], y_days[tr])
    oof_days[va] = np.clip(mr.predict(X_client.iloc[va]), 0.5, 120.0)
days_rmse = float(np.sqrt(np.mean((y_days - oof_days) ** 2)))
days_base_rmse = float(np.sqrt(np.mean((y_days - y_days.mean()) ** 2)))

results = [
    eval_oof("Constant Prevalence Baseline", y, oof_const),
    eval_oof("Simple LR (Age+Type+Fee+Photo)", y, oof_lr_simple),
    eval_oof("Full Client-Feature LR", y, oof_lr_full),
    eval_oof("Client LightGBM (Raw)", y, oof_lgb_client_raw),
    eval_oof("Client LightGBM + Platt Calib", y, oof_lgb_client_platt),
    eval_oof("Client LightGBM + Isotonic Calib", y, oof_lgb_client_iso),
    eval_oof("Multimodal LightGBM (+API/SVD)", y, oof_lgb_multi),
]

# Error analysis by Species and Age bucket (using Platt-calibrated client model)
best_oof = oof_lgb_client_platt
df_err = pd.DataFrame({
    "y": y, "p": best_oof, "Type": df["Type"].map({1: "Dog", 2: "Cat"}),
    "AgeBucket": pd.cut(df["Age"], [-1, 3, 12, 36, 999], labels=["0-3m (Baby)", "4-12m (Young)", "13-36m (Adult)", "37m+ (Senior)"])
})
subgroup_species = {}
for k, g in df_err.groupby("Type"):
    subgroup_species[k] = {
        "n": int(len(g)), "pos_rate": round(float(g["y"].mean()), 4),
        "pred_mean": round(float(g["p"].mean()), 4),
        "roc_auc": round(float(roc_auc_score(g["y"], g["p"])), 4),
        "brier": round(float(brier_score_loss(g["y"], g["p"])), 4),
    }
subgroup_age = {}
for k, g in df_err.groupby("AgeBucket", observed=False):
    subgroup_age[str(k)] = {
        "n": int(len(g)), "pos_rate": round(float(g["y"].mean()), 4),
        "pred_mean": round(float(g["p"].mean()), 4),
        "roc_auc": round(float(roc_auc_score(g["y"], g["p"])), 4),
        "brier": round(float(brier_score_loss(g["y"], g["p"])), 4),
    }

# Fit final compact client-side LightGBM + Platt calibration on full dataset and export compact JSON
final_lgb = lgb.LGBMClassifier(**lgb_params)
final_lgb.fit(X_client, y)

# Fit Platt on OOF logits (unbiased!)
oof_logits = np.log(np.clip(oof_lgb_client_raw, 1e-6, 1-1e-6) / (1 - np.clip(oof_lgb_client_raw, 1e-6, 1-1e-6)))
final_platt = LogisticRegression(C=1e6)
final_platt.fit(oof_logits.reshape(-1, 1), y)
platt_a = float(final_platt.coef_[0][0])
platt_b = float(final_platt.intercept_[0])

# Also fit lightweight standardized LR for interpretable per-pet explanation weights
lr_expl = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.5, max_iter=500))])
lr_expl.fit(X_client, y)
sc_mean = lr_expl.named_steps["sc"].mean_.tolist()
sc_std = lr_expl.named_steps["sc"].scale_.tolist()
lr_coef = lr_expl.named_steps["lr"].coef_[0].tolist()

# Compact tree serializer for pure-JS execution
def serialize_tree(node):
    if "leaf_value" in node:
        return [round(float(node["leaf_value"]), 5)]
    return [
        int(node["split_feature"]),
        round(float(node["threshold"]), 5),
        serialize_tree(node["left_child"]),
        serialize_tree(node["right_child"]),
    ]

dump = final_lgb.booster_.dump_model()
trees = [serialize_tree(t["tree_structure"]) for t in dump["tree_info"]]
base_score = float(np.log(y.mean() / (1 - y.mean()))) # LightGBM binary init_score

# Verify parity of our compact tree evaluator vs LightGBM predict(raw_score=True)
def eval_tree(node, row):
    if len(node) == 1:
        return node[0]
    feat, thresh, left, right = node
    return eval_tree(left, row) if row[feat] <= thresh else eval_tree(right, row)

sample_X = X_client.iloc[:200].values
lgb_raw_pred = final_lgb.predict(sample_X, raw_score=True)
js_raw_pred = np.array([base_score + sum(eval_tree(t, r) for t in trees) for r in sample_X])
# Check if init_score is already inside tree 0 or added separately
diff_with_base = np.max(np.abs(lgb_raw_pred - js_raw_pred))
diff_no_base = np.max(np.abs(lgb_raw_pred - (js_raw_pred - base_score)))
if diff_no_base < diff_with_base:
    init_score_val = 0.0
    max_parity_err = float(diff_no_base)
else:
    init_score_val = base_score
    max_parity_err = float(diff_with_base)

importances = final_lgb.booster_.feature_importance(importance_type="gain")
imp_norm = (importances / importances.sum()).tolist()
top_feats = sorted(zip(client_feature_names, imp_norm), key=lambda x: -x[1])[:12]

export_obj = {
    "model_name": "adoption_ranker",
    "version": "1.0",
    "task": "binary_long_stay_adoption_speed_4",
    "features": client_feature_names,
    "init_score": round(init_score_val, 6),
    "platt": {"a": round(platt_a, 6), "b": round(platt_b, 6)},
    "trees": trees,
    "explanation_linear": {
        "mean": [round(x, 4) for x in sc_mean],
        "std": [round(x, 4) for x in sc_std],
        "coef": [round(x, 4) for x in lr_coef],
    },
    "feature_importance_top12": [[f, round(v, 4)] for f, v in top_feats],
    "cv_metrics": results,
    "expected_days_rmse": {"model": round(days_rmse, 3), "baseline": round(days_base_rmse, 3)},
    "subgroup_species": subgroup_species,
    "subgroup_age": subgroup_age,
    "parity_max_abs_err": round(max_parity_err, 6),
}

out_path = os.path.join(MOD_DIR, "adoption_ranker.json")
with open(out_path, "w") as f:
    json.dump(export_obj, f, separators=(",", ":"))

# Save OOF predictions for plotting in notebook
np.savez_compressed(
    os.path.join(ART_DIR, "model1_oof.npz"),
    y=y, oof_lr_simple=oof_lr_simple, oof_lgb_raw=oof_lgb_client_raw,
    oof_lgb_platt=oof_lgb_client_platt, oof_lgb_multi=oof_lgb_multi
)

print(f"Model 1 finished in {time.time()-t0:.1f}s | Export size: {os.path.getsize(out_path):,} bytes | Parity err: {max_parity_err:.6f}")
for r in results:
    print(f"  {r['model']:34s} | AUC={r['roc_auc']:.4f} | PR-AUC={r['pr_auc']:.4f} | Brier={r['brier']:.4f} | ECE={r['ece']:.4f} | Top20% Lift={r['top20']['lift']:.2f}x")
print("Expected-days RMSE:", round(days_rmse, 3), "vs baseline:", round(days_base_rmse, 3))
print("Subgroup species:", json.dumps(subgroup_species))
print("Subgroup age:", json.dumps(subgroup_age))
print("Top 8 features:", top_feats[:8])
