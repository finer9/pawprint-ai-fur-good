import os, json, glob
import numpy as np
import pandas as pd
from PIL import Image

BASE = "/workspace/petfinder-ai-fur-good-20261218/data"
OUT = "/workspace/petfinder-ai-fur-good-20261218/data_audit.md"

ap_dir = os.path.join(BASE, "petfinder-adoption-prediction")
pw_dir = os.path.join(BASE, "petfinder-pawpularity-score")

def dir_summary(d):
    items = sorted(os.listdir(d))
    out = []
    for it in items:
        p = os.path.join(d, it)
        if os.path.isdir(p):
            cnt = sum(len(files) for _, _, files in os.walk(p))
            out.append(f"- `{it}/` ({cnt:,} files)")
        else:
            sz = os.path.getsize(p)
            out.append(f"- `{it}` ({sz:,} bytes)")
    return "\n".join(out)

ap_train = pd.read_csv(os.path.join(ap_dir, "train", "train.csv"))
ap_test = pd.read_csv(os.path.join(ap_dir, "test", "test.csv"))
breeds = pd.read_csv(os.path.join(ap_dir, "breed_labels.csv"))
colors = pd.read_csv(os.path.join(ap_dir, "color_labels.csv"))
states = pd.read_csv(os.path.join(ap_dir, "state_labels.csv"))

ap_train_imgs = glob.glob(os.path.join(ap_dir, "train_images", "*.jpg"))
ap_test_imgs = glob.glob(os.path.join(ap_dir, "test_images", "*.jpg"))
ap_train_sent = glob.glob(os.path.join(ap_dir, "train_sentiment", "*.json"))
ap_train_meta = glob.glob(os.path.join(ap_dir, "train_metadata", "*.json"))

rng = np.random.default_rng(42)
ap_sample = rng.choice(ap_train_imgs, size=min(300, len(ap_train_imgs)), replace=False)
ap_dims = [Image.open(p).size for p in ap_sample]
ap_w = [d[0] for d in ap_dims]
ap_h = [d[1] for d in ap_dims]

pw_train = pd.read_csv(os.path.join(pw_dir, "train.csv"))
pw_test = pd.read_csv(os.path.join(pw_dir, "test.csv"))
pw_train_imgs = glob.glob(os.path.join(pw_dir, "train", "*.jpg"))
pw_test_imgs = glob.glob(os.path.join(pw_dir, "test", "*.jpg"))

pw_sample = rng.choice(pw_train_imgs, size=min(300, len(pw_train_imgs)), replace=False)
pw_dims = [Image.open(p).size for p in pw_sample]
pw_w = [d[0] for d in pw_dims]
pw_h = [d[1] for d in pw_dims]

as_counts = ap_train["AdoptionSpeed"].value_counts().sort_index()
as_pct = (as_counts / len(ap_train) * 100).round(2)

ap_miss = ap_train.isna().sum()
ap_miss = ap_miss[ap_miss > 0]
pw_miss = pw_train.isna().sum()
pw_miss = pw_miss[pw_miss > 0]

n_rescuers = ap_train["RescuerID"].nunique()
top_rescuers = ap_train["RescuerID"].value_counts().head(5)

species_map = {1: "Dog", 2: "Cat"}
sp_df = ap_train.groupby("Type").agg(
    count=("PetID", "count"),
    long_stay_rate=("AdoptionSpeed", lambda s: (s == 4).mean()),
    mean_age=("Age", "mean"),
    median_age=("Age", "median"),
    mean_photos=("PhotoAmt", "mean"),
    pct_fee_gt0=("Fee", lambda s: (s > 0).mean())
)

pw_meta_cols = [c for c in pw_train.columns if c not in ("Id", "Pawpularity")]
pw_flag_stats = []
for c in pw_meta_cols:
    m1 = pw_train.loc[pw_train[c] == 1, "Pawpularity"].mean()
    m0 = pw_train.loc[pw_train[c] == 0, "Pawpularity"].mean()
    rate = pw_train[c].mean() * 100
    pw_flag_stats.append((c, rate, m1, m0, m1 - m0))

sent_sample_keys = list(json.load(open(ap_train_sent[0])).keys()) if ap_train_sent else []
meta_sample_keys = list(json.load(open(ap_train_meta[0])).keys()) if ap_train_meta else []

md = []
md.append("# PetFinder.my - AI Fur Good: Exploratory Data Audit\n")
md.append("Generated automatically from the extracted Kaggle competition dataset (`173,794` files).\n")

md.append("## 1. Dataset 1: `petfinder-adoption-prediction`\n")
md.append("### Directory Layout\n" + dir_summary(ap_dir) + "\n")
md.append(f"- **Train rows:** `{len(ap_train):,}` profiles x `{ap_train.shape[1]}` columns")
md.append(f"- **Test rows:** `{len(ap_test):,}` profiles x `{ap_test.shape[1]}` columns")
md.append(f"- **Train images:** `{len(ap_train_imgs):,}` JPEGs (sample n=300 width median `{int(np.median(ap_w))}`px [IQR {int(np.percentile(ap_w,25))}-{int(np.percentile(ap_w,75))}], height median `{int(np.median(ap_h))}`px [IQR {int(np.percentile(ap_h,25))}-{int(np.percentile(ap_h,75))}])")
md.append(f"- **Test images:** `{len(ap_test_imgs):,}` JPEGs")
md.append(f"- **Train sentiment JSONs:** `{len(ap_train_sent):,}` (keys: `{sent_sample_keys}`)")
md.append(f"- **Train vision-metadata JSONs:** `{len(ap_train_meta):,}` (keys: `{meta_sample_keys}`)")
md.append(f"- **Lookup tables:** `breed_labels.csv` (`{len(breeds)}` breeds), `color_labels.csv` (`{len(colors)}` colors), `state_labels.csv` (`{len(states)}` Malaysian states)")
md.append(f"- **Unique `RescuerID` in train:** `{n_rescuers:,}` (top rescuer has `{top_rescuers.iloc[0]}` listings; StratifiedGroupKFold by `RescuerID` prevents shelter-level leakage)\n")

md.append("### Columns & Missing Values (Train)")
md.append(f"Columns: `{list(ap_train.columns)}`\n")
if len(ap_miss):
    for k, v in ap_miss.items():
        md.append(f"- `{k}`: `{v:,}` missing ({v/len(ap_train)*100:.2f}%)")
else:
    md.append("- No missing values.")
md.append("")

md.append("### Target Distribution (`AdoptionSpeed`)")
md.append("| AdoptionSpeed | Meaning | Count | Share |")
md.append("|---:|---|---:|---:|")
meanings = {0: "Same day", 1: "1-7 days", 2: "8-30 days", 3: "31-90 days", 4: "Not adopted after 100 days (Long-Stay)"}
for k in range(5):
    md.append(f"| {k} | {meanings[k]} | {as_counts[k]:,} | {as_pct[k]:.2f}% |")
md.append("")

md.append("### Species Breakdown (Train)")
md.append("| Type | Count | Long-Stay Rate (`==4`) | Mean Age (mo) | Median Age (mo) | Mean Photos | Fee > 0 |")
md.append("|---|---:|---:|---:|---:|---:|---:|")
for t, row in sp_df.iterrows():
    md.append(f"| {species_map.get(t, t)} | {int(row['count']):,} | {row['long_stay_rate']*100:.2f}% | {row['mean_age']:.1f} | {row['median_age']:.1f} | {row['mean_photos']:.2f} | {row['pct_fee_gt0']*100:.1f}% |")
md.append("")

md.append("## 2. Dataset 2: `petfinder-pawpularity-score`\n")
md.append("### Directory Layout\n" + dir_summary(pw_dir) + "\n")
md.append(f"- **Train rows:** `{len(pw_train):,}` photos x `{pw_train.shape[1]}` columns")
md.append(f"- **Test rows:** `{len(pw_test):,}` photos x `{pw_test.shape[1]}` columns")
md.append(f"- **Train images:** `{len(pw_train_imgs):,}` JPEGs (sample n=300 width median `{int(np.median(pw_w))}`px [IQR {int(np.percentile(pw_w,25))}-{int(np.percentile(pw_w,75))}], height median `{int(np.median(pw_h))}`px [IQR {int(np.percentile(pw_h,25))}-{int(np.percentile(pw_h,75))}])")
md.append(f"- **Test images:** `{len(pw_test_imgs):,}` JPEGs")
md.append(f"- **Missing values:** `{len(pw_miss)}` columns with NaNs\n")

md.append("### Target Distribution (`Pawpularity`)")
q = pw_train["Pawpularity"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
md.append(f"- Mean: `{q['mean']:.2f}`, Std: `{q['std']:.2f}`, Min: `{q['min']:.0f}`, P5: `{q['5%']:.0f}`, P25: `{q['25%']:.0f}`, Median: `{q['50%']:.0f}`, P75: `{q['75%']:.0f}`, P95: `{q['95%']:.0f}`, Max: `{q['max']:.0f}`")
md.append(f"- Constant-mean baseline RMSE: `{pw_train['Pawpularity'].std(ddof=0):.4f}`")
md.append(f"- Right-tail ceiling: `Pawpularity == 100` appears `{(pw_train['Pawpularity']==100).sum()}` times ({(pw_train['Pawpularity']==100).mean()*100:.2f}%).\n")

md.append("### Binary Photo Composition Flags vs. Mean Pawpularity")
md.append("| Feature | Prevalence | Mean when 1 | Mean when 0 | Raw Delta |")
md.append("|---|---:|---:|---:|---:|")
for c, rate, m1, m0, d in sorted(pw_flag_stats, key=lambda x: -abs(x[4])):
    md.append(f"| `{c}` | {rate:.1f}% | {m1:.2f} | {m0:.2f} | {d:+.2f} |")
md.append("")

md.append("## 3. Key Modeling Implications")
md.append(f"1. **Grouped Validation for Adoption Ranker:** `RescuerID` has `{n_rescuers:,}` unique shelters/rescuers with heavy concentration (top rescuer has `{top_rescuers.iloc[0]}` listings). Using `StratifiedGroupKFold(n_splits=5)` grouped by `RescuerID` prevents shelter-identity leakage.")
md.append(f"2. **Pre-Computed Multimodal Signals:** `train_sentiment/` (`{len(ap_train_sent):,}` JSONs) and `train_metadata/` (`{len(ap_train_meta):,}` Vision API JSONs) are available for almost all train profiles.")
md.append("3. **Pawpularity Visual Signal:** Metadata flags alone have weak marginal deltas (+/-0.5 to +/-2.6 points vs std 20.59). Extracting pixel-level visual features directly from the 9,912 JPEGs (brightness, contrast, sharpness/Laplacian variance, saturation, center-vs-border salience, aspect ratio, color histograms, edge density) enables an in-browser HTML5 Canvas + compact model scorer at $0 server cost.")

text = "\n".join(md)
with open(OUT, "w") as f:
    f.write(text)
print(text)