# Pawprint — AI Fur Good

**Zero-Cost Client-Side ML for Verified Rescue Quests & Pet Portrait Studio**  
*Entry for the PetFinder.my – AI Fur Good Kaggle Research Hackathon by Joshua Finer*

- **Live Demo (Static GitHub Pages, $0/mo):** https://finer9.github.io/pawprint-ai-fur-good/
- **End-to-End Kaggle Notebook:** `notebooks/petfinder_ai_fur_good_solution.ipynb` (reproduces all 4 models, plots, and JSON exports in ~26s on CPU)
- **License:** MIT (code) · CC BY 4.0 (documentation)

## Overview
Pawprint turns everyday pet-lover engagement into sustainable shelter funding at **$0 hosting cost** and **$0 ML inference cost** by running four cross-validated machine learning models (**79.6 KB total uncompressed**) directly inside the browser:

1. **Daily Rescue Quests + Long-Stay Ranker (`adoption_ranker.json`, 30.5 KB):** 100-tree LightGBM + Platt calibration trained on 14,993 PetFinder profiles with 5-fold `StratifiedGroupKFold(RescuerID)` to focus sponsor-matched micro-donations on long-stay pets most at risk of being overlooked (**2.04× Top-20% lift**).
2. **Pet Portrait Studio & Photo Coach (`pawpularity_scorer.json`, 19.9 KB):** Extracts 68 HTML5-Canvas visual features locally in ~8 ms, scores any uploaded pet photo with a Ridge + 90-tree LightGBM blend, surfaces empirical photo-coaching tips, applies 1-click Canvas portrait enhancement, and pairs owners with a lookalike shelter twin ($2–$5 simulated micro-donation).
3. **Verified Engagement & Bot/Abuse Defense (`abuse_filter.json`, 25.0 KB):** 18-feature behavioral telemetry classifier (LR + 80-tree LightGBM) with a 3-tier **Pass / 1-Tap Paw Step-Up / Hard Block** policy blocking **94.06%** of simulated sponsor-budget leakage at **0.99%** hard human false-positive rate.
4. **Contextual Sponsor-Ask Policy & Unit Economics (`impact_simulator.json`, 4.2 KB):** 5-fold cross-fitted IPS & Doubly Robust (DR) off-policy evaluation paired with an interactive 1,000-MAU unit-economics calculator (**95.6%–96.7%** net margin to shelters vs. 45.2%–84.3% for a Cloud LLM/Vision API stack).

## Verified Cross-Validation Metrics

| Model | Validation Scheme | Primary Metric | Baseline | Export Size |
|---|---|---|---|---:|
| Model 1: `adoption_ranker` | 5-Fold StratifiedGroupKFold (`RescuerID`) | ROC-AUC **0.7470**, ECE **0.0066**, Top-20% Lift **2.04×** | Simple LR: AUC 0.6550, Lift 1.46× | 30.53 KB |
| Model 2: `pawpularity_scorer` | 5-Fold StratifiedKFold (9,912 photos) | Canvas Blend RMSE **20.4711** (R² **0.0116**) | Constant Mean: 20.5912; Meta Ridge: 20.5925 | 19.85 KB |
| Model 3: `abuse_filter` | 5-Fold StratifiedKFold + LOAO Unseen Attack | ROC-AUC **0.9913**, Leakage Blocked **94.06%** @ 0.99% FPR | Rate-Limit + Honeypot: AUC 0.8481 (68.8% blocked) | 25.02 KB |
| Model 4: `impact_simulator` | 5-Fold Cross-Fitted IPS & Doubly Robust OPE | DR **$0.1556/session** [95% CI $0.1327–$0.1780] | Random: $0.0814; Fixed $3: $0.0785 | 4.17 KB |

**Total client-side ML bundle:** `81,481 bytes` (**79.57 KB**). Combined 1,000-call browser inference latency across Models 1–3: **7.0 ms** (`0.007 ms/call`).

## Run Locally
```bash
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000
```

## AI-Assisted Development Disclosure
AI-assisted coding, image-generation (for the 8 original CC0 demo pet portraits), and neural TTS narration tools were used during development and documentation (total estimated development API/compute cost < $10). **Zero paid AI APIs or LLMs are called at runtime** in the deployed Pawprint application ($0.00 inference cost per 1,000 MAU).
