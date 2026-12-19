
import os, json, time, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
t0 = time.time()

BASE = "/workspace/petfinder-ai-fur-good-20261218"
PW_DIR = os.path.join(BASE, "data", "petfinder-pawpularity-score")
ART_DIR = os.path.join(BASE, "artifacts")
MOD_DIR = os.path.join(ART_DIR, "models")
CACHE_CSV = os.path.join(ART_DIR, "pawpularity_visual_features_v2.csv")

pw_train = pd.read_csv(os.path.join(PW_DIR, "train.csv"))
meta_cols = [c for c in pw_train.columns if c not in ("Id", "Pawpularity")]

def extract_one_image_v2(img_id):
    p = os.path.join(PW_DIR, "train", f"{img_id}.jpg")
    fsize = os.path.getsize(p)
    with Image.open(p) as im:
        orig_w, orig_h = im.size
        im_rgb = im.convert("RGB").resize((128, 128), Image.BILINEAR)
        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # Aspect, resolution & compression density (bytes per pixel -> visual complexity/clutter proxy!)
    aspect = float(orig_w) / float(max(orig_h, 1))
    log_area = float(np.log1p(orig_w * orig_h))
    bpp = float(fsize) / float(max(orig_w * orig_h, 1))
    is_portrait = 1.0 if orig_h > orig_w * 1.05 else 0.0
    is_square = 1.0 if abs(orig_w - orig_h) <= 0.05 * max(orig_w, orig_h) else 0.0

    # Global RGB & Lum
    r_mean, g_mean, b_mean = float(r.mean()), float(g.mean()), float(b.mean())
    r_std, g_std, b_std = float(r.std()), float(g.std()), float(b.std())
    lum_mean, lum_std = float(lum.mean()), float(lum.std())
    p10, p50, p90 = np.percentile(lum, [10, 50, 90])
    dyn_range = float(p90 - p10)
    dark_clip = float((lum < 0.08).mean())
    bright_clip = float((lum > 0.92).mean())

    # Saturation & colorfulness
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
    sat_mean, sat_std = float(sat.mean()), float(sat.std())
    rg, yb = r - g, 0.5 * (r + g) - b
    colorfulness = float(np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2))
    warmth = float(r_mean - b_mean)
    neutral_frac = float((sat < 0.12).mean())
    vivid_frac = float((sat > 0.50).mean())

    # Edge / sharpness / background clutter
    lap = -4.0 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:]
    lap_var = float(np.log1p(lap.var() * 10000.0))
    gx = lum[1:-1, 2:] - lum[1:-1, :-2]
    gy = lum[2:, 1:-1] - lum[:-2, 1:-1]
    grad = np.sqrt(gx * gx + gy * gy)
    grad_mean, grad_std = float(grad.mean()), float(grad.std())
    edge_frac = float((grad > 0.15).mean())

    # Center vs border (subject pop vs background clutter!)
    c_mask = np.zeros((128, 128), dtype=bool)
    c_mask[32:96, 32:96] = True
    center_lum_delta = float(lum[c_mask].mean() - lum[~c_mask].mean())
    center_sat_delta = float(sat[c_mask].mean() - sat[~c_mask].mean())

    c_grad = grad[31:95, 31:95]
    b_grad_mask = np.ones_like(grad, dtype=bool)
    b_grad_mask[31:95, 31:95] = False
    center_edge = float(c_grad.mean())
    border_edge = float(grad[b_grad_mask].mean())
    subject_pop = float(center_edge / max(border_edge, 1e-4))
    bg_clutter = float(np.log1p(lap[~b_grad_mask == False].var() * 10000.0)) if b_grad_mask.any() else lap_var

    c_lap = lap[31:95, 31:95]
    center_sharp = float(np.log1p(c_lap.var() * 10000.0))
    sharp_ratio = float(center_sharp - lap_var)

    # Framing, symmetry, collage seams
    rot_grad = float(grad[21:105, 21:105].mean()) / float(max(grad_mean, 1e-5))
    h_sym = float(1.0 - np.abs(lum[:, :64] - lum[:, 64:][:, ::-1]).mean())
    border_std = float(np.mean([lum[:8, :].std(), lum[-8:, :].std(), lum[:, :8].std(), lum[:, -8:].std()]))
    collage_seam = max(float(np.abs(lum[:, 63] - lum[:, 64]).mean()), float(np.abs(lum[63, :] - lum[64, :]).mean()))
    upper_c_contrast = float(lum[20:72, 36:92].std())

    # 3x3 spatial pyramid of luminance & edge energy (18 features - super fast in Canvas!)
    grid_lum = []
    grid_edge = []
    for i in range(3):
        for j in range(3):
            sl_r = slice(i*42, (i+1)*42)
            sl_c = slice(j*42, (j+1)*42)
            grid_lum.append(float(lum[sl_r, sl_c].mean()))
            grid_edge.append(float(grad[i*42:min((i+1)*42, 126), j*42:min((j+1)*42, 126)].mean()))
    lighting_evenness = float(np.std(grid_lum))

    # 6-bin color/luminance histogram
    hist_l, _ = np.histogram(lum, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.01], density=False)
    hist_l = (hist_l / float(lum.size)).tolist()

    return (
        img_id, orig_w, orig_h, aspect, log_area, bpp, is_portrait, is_square,
        r_mean, g_mean, b_mean, r_std, g_std, b_std,
        lum_mean, lum_std, float(p10), float(p50), float(p90), dyn_range, dark_clip, bright_clip,
        sat_mean, sat_std, colorfulness, warmth, neutral_frac, vivid_frac,
        lap_var, grad_mean, grad_std, edge_frac,
        center_lum_delta, center_sat_delta, center_edge, border_edge, subject_pop, bg_clutter,
        center_sharp, sharp_ratio, rot_grad, h_sym, border_std, collage_seam, lighting_evenness, upper_c_contrast,
        *grid_lum, *grid_edge, *hist_l
    )

VIS_COLS = [
    "orig_w", "orig_h", "aspect", "log_area", "bpp", "is_portrait", "is_square",
    "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
    "lum_mean", "lum_std", "lum_p10", "lum_p50", "lum_p90", "dyn_range", "dark_clip", "bright_clip",
    "sat_mean", "sat_std", "colorfulness", "warmth", "neutral_frac", "vivid_frac",
    "lap_var", "grad_mean", "grad_std", "edge_frac",
    "center_lum_delta", "center_sat_delta", "center_edge", "border_edge", "subject_pop", "bg_clutter",
    "center_sharp", "sharp_ratio", "rot_grad", "h_sym", "border_std", "collage_seam", "lighting_evenness", "upper_c_contrast",
    *[f"grid_lum_{i}" for i in range(9)],
    *[f"grid_edge_{i}" for i in range(9)],
    *[f"hist_l_{i}" for i in range(5)],
]

if os.path.exists(CACHE_CSV):
    vis_df = pd.read_csv(CACHE_CSV)
else:
    ids = pw_train["Id"].tolist()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(extract_one_image_v2, ids, chunksize=64))
    vis_df = pd.DataFrame(rows, columns=["Id"] + VIS_COLS)
    vis_df.to_csv(CACHE_CSV, index=False)

df = pw_train.merge(vis_df, on="Id", how="inner")
y = df["Pawpularity"].values.astype(float)
y_bins = pd.qcut(y, q=10, labels=False, duplicates="drop")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(df, y_bins))

def eval_reg(name, y_true, oof_pred):
    return {
        "model": name,
        "rmse": round(float(root_mean_squared_error(y_true, oof_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, oof_pred)), 4),
        "r2": round(float(r2_score(y_true, oof_pred)), 4),
    }

oof_const = np.zeros(len(y))
oof_meta_ridge = np.zeros(len(y))
oof_vis_ridge = np.zeros(len(y))
oof_vis_lgb = np.zeros(len(y))
oof_vis_blend = np.zeros(len(y))
oof_comb_blend = np.zeros(len(y))

lgb_reg_params = dict(
    objective="regression", n_estimators=90, learning_rate=0.03,
    num_leaves=11, max_depth=3, min_child_samples=60,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    reg_alpha=5.0, reg_lambda=25.0, random_state=42, verbose=-1, n_jobs=4,
)

for tr, va in folds:
    oof_const[va] = y[tr].mean()
    # Metadata Ridge
    pm = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=500.0))])
    pm.fit(df.iloc[tr][meta_cols], y[tr])
    oof_meta_ridge[va] = np.clip(pm.predict(df.iloc[va][meta_cols]), 1, 100)
    # Visual Ridge
    pv = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1000.0))])
    pv.fit(df.iloc[tr][VIS_COLS], y[tr])
    p_vr = np.clip(pv.predict(df.iloc[va][VIS_COLS]), 1, 100)
    oof_vis_ridge[va] = p_vr
    # Visual LightGBM
    ml = lgb.LGBMRegressor(**lgb_reg_params)
    ml.fit(df.iloc[tr][VIS_COLS], y[tr])
    p_vl = np.clip(ml.predict(df.iloc[va][VIS_COLS]), 1, 100)
    oof_vis_lgb[va] = p_vl
    # Visual Blend (0.55 Ridge + 0.45 LightGBM)
    oof_vis_blend[va] = 0.55 * p_vr + 0.45 * p_vl
    # Combined Visual + Metadata Blend
    comb_cols = VIS_COLS + meta_cols
    pc = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1000.0))])
    pc.fit(df.iloc[tr][comb_cols], y[tr])
    mc = lgb.LGBMRegressor(**lgb_reg_params)
    mc.fit(df.iloc[tr][comb_cols], y[tr])
    oof_comb_blend[va] = np.clip(0.55 * pc.predict(df.iloc[va][comb_cols]) + 0.45 * mc.predict(df.iloc[va][comb_cols]), 1, 100)

results = [
    eval_reg("Constant Mean Baseline", y, oof_const),
    eval_reg("Metadata Flags Only (Ridge)", y, oof_meta_ridge),
    eval_reg("Canvas Visual Features (Ridge)", y, oof_vis_ridge),
    eval_reg("Canvas Visual Features (LightGBM)", y, oof_vis_lgb),
    eval_reg("Canvas Visual Blend (Ridge+LGBM)", y, oof_vis_blend),
    eval_reg("Combined Visual+Metadata Blend", y, oof_comb_blend),
]

# Fit final browser-deployable Visual Blend (Ridge + LightGBM) on full dataset
final_sc = StandardScaler().fit(df[VIS_COLS])
final_rg = Ridge(alpha=1000.0).fit(final_sc.transform(df[VIS_COLS]), y)
final_lgb = lgb.LGBMRegressor(**lgb_reg_params).fit(df[VIS_COLS], y)

def serialize_tree(node):
    if "leaf_value" in node:
        return [round(float(node["leaf_value"]), 5)]
    return [int(node["split_feature"]), round(float(node["threshold"]), 5), serialize_tree(node["left_child"]), serialize_tree(node["right_child"])]

trees = [serialize_tree(t["tree_structure"]) for t in final_lgb.booster_.dump_model()["tree_info"]]

def eval_tree(node, row):
    if len(node) == 1:
        return node[0]
    f, th, l, r = node
    return eval_tree(l, row) if row[f] <= th else eval_tree(r, row)

sample_X = df[VIS_COLS].iloc[:200].values
py_blend = 0.55 * final_rg.predict(final_sc.transform(sample_X)) + 0.45 * final_lgb.predict(sample_X)
rg_mean = final_sc.mean_
rg_std = final_sc.scale_
rg_coef = final_rg.coef_
rg_int = float(final_rg.intercept_)
js_blend = np.array([
    0.55 * (rg_int + float(np.dot((r - rg_mean) / rg_std, rg_coef))) +
    0.45 * sum(eval_tree(t, r) for t in trees)
    for r in sample_X
])
parity_err = float(np.max(np.abs(py_blend - js_blend)))

# Actionable Photo Coaching Insights (honestly aligned with data direction!)
coaching_specs = [
    ("bg_clutter", "Clean Uncluttered Background", "low", "Soften or crop busy backgrounds — clean portrait backdrops score higher"),
    ("center_lum_delta", "Subject-vs-Backdrop Lighting", "high", "Light the pet brighter than the background so the pet pops immediately"),
    ("subject_pop", "Center Subject Focus Pop", "high", "Frame the pet cleanly in the center with softer edges (Studio Portrait Bokeh)"),
    ("lum_mean", "Balanced Daylight Exposure", "high", "Lift dark shadows to bright, natural daylight exposure"),
    ("sat_mean", "Natural Color Vibrancy", "high", "Avoid flat gray lighting; gentle warmth & saturation improves engagement"),
    ("bpp", "Clean High-Clarity Framing", "low", "Avoid cluttered collage/textured frames; simple crisp portraits perform best"),
]
coef_map = dict(zip(VIS_COLS, rg_coef))
coaching_insights = []
for f, label, good_dir, tip in coaching_specs:
    q25, q50, q75 = np.percentile(df[f], [25, 50, 75])
    m_hi = float(df.loc[df[f] >= q75, "Pawpularity"].mean())
    m_lo = float(df.loc[df[f] <= q25, "Pawpularity"].mean())
    lift = (m_hi - m_lo) if good_dir == "high" else (m_lo - m_hi)
    coaching_insights.append({
        "feature": f, "label": label, "good_direction": good_dir, "tip": tip,
        "std_ridge_beta": round(float(coef_map[f]), 3),
        "q25": round(float(q25), 4), "q50": round(float(q50), 4), "q75": round(float(q75), 4),
        "empirical_quartile_lift": round(lift, 2),
    })

imps = final_lgb.booster_.feature_importance(importance_type="gain")
imp_norm = (imps / imps.sum()).tolist()
top_vis_feats = sorted(zip(VIS_COLS, imp_norm), key=lambda x: -x[1])[:12]
pct_grid = [round(float(np.percentile(oof_vis_blend, p)), 2) for p in range(0, 101, 5)]

export_obj = {
    "model_name": "pawpularity_scorer",
    "version": "2.0",
    "task": "regression_pawpularity_1_100_canvas_blend",
    "canvas_size": 128,
    "blend_weights": {"ridge": 0.55, "lgbm": 0.45},
    "features": VIS_COLS,
    "ridge": {
        "mean": [round(float(x), 5) for x in rg_mean],
        "std": [round(float(x), 5) for x in rg_std],
        "coef": [round(float(x), 5) for x in rg_coef],
        "intercept": round(rg_int, 5),
    },
    "trees": trees,
    "coaching_insights": coaching_insights,
    "oof_percentiles_step5": pct_grid,
    "feature_importance_top12": [[f, round(v, 4)] for f, v in top_vis_feats],
    "cv_metrics": results,
    "parity_max_abs_err": round(parity_err, 6),
}

out_path = os.path.join(MOD_DIR, "pawpularity_scorer.json")
with open(out_path, "w") as f:
    json.dump(export_obj, f, separators=(",", ":"))

np.savez_compressed(
    os.path.join(ART_DIR, "model2_oof.npz"),
    y=y, oof_meta_ridge=oof_meta_ridge, oof_vis_ridge=oof_vis_ridge,
    oof_vis_lgb=oof_vis_lgb, oof_vis_blend=oof_vis_blend, oof_comb_blend=oof_comb_blend
)

print(f"Model 2 v2 finished in {time.time()-t0:.1f}s | Export size: {os.path.getsize(out_path):,} bytes | Parity err: {parity_err:.6f}")
for r in results:
    print(f"  {r['model']:40s} | RMSE={r['rmse']:.4f} | MAE={r['mae']:.4f} | R2={r['r2']:.4f}")
print("Coaching insights:")
for c in coaching_insights:
    print(f"  {c['label']:30s} ({c['good_direction']:4s}) | beta={c['std_ridge_beta']:+.3f} | lift={c['empirical_quartile_lift']:+.2f} pts")
