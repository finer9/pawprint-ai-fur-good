# Pawprint — AI Fur Good

**Zero-Cost Client-Side ML for Verified Rescue Quests & Pet Portrait Studio**  
*Entry for the PetFinder.my – AI Fur Good Kaggle Research Hackathon by Joshua Finer*

- **Live Demo (Static GitHub Pages, $0/mo):** https://finer9.github.io/pawprint-ai-fur-good/
- **Public Kaggle Notebook:** https://www.kaggle.com/code/joshuafiner/pawprint-ai-fur-good-4-client-side-models (source: `notebooks/petfinder_ai_fur_good_solution.ipynb`; trains, cross-validates, and exports all 4 models and plots; about 26s on local CPU, and the Kaggle run completed end to end)
- **Demo Video (2:45, 1080p):** https://youtu.be/kCFK3aYAtWg
- **License:** MIT (code) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (documentation)

## Overview
Pawprint turns everyday pet-lover engagement into shelter funding at **$0 hosting cost** and **$0 ML inference cost** by running four cross-validated machine learning models (**81,481 bytes / 79.6 KiB of JSON**) directly inside the browser. Payments, sponsor matches, and the ledger are simulated; no money is collected or transferred.

1. **Daily Rescue Quests + Long-Stay Ranker (`adoption_ranker.json`, 30.5 KiB):** 100-tree LightGBM + Platt calibration trained on 14,993 PetFinder profiles with 5-fold `StratifiedGroupKFold(RescuerID)`. The top 20% of prioritized pets contain **2.04×** the overall share of long-stay pets (`AdoptionSpeed == 4`).
2. **Pet Portrait Studio & Photo Coach (`pawpularity_scorer.json`, 19.9 KiB):** Extracts 68 HTML5-Canvas visual features locally in ~8–13 ms, scores an uploaded pet photo with a Ridge + 90-tree LightGBM blend, shows observational photo-coaching comparisons, applies 1-click Canvas portrait enhancement, and offers a downloadable card with a simulated $2–$5 donation.
3. **Bot & Abuse Defense (`abuse_filter.json`, 25.0 KiB):** 18-feature telemetry classifier (LR + 80-tree LightGBM) with a 3-tier **Pass / 1-Tap Paw Step-Up / Hard Block** policy. Hard blocks alone stop **85.73%** of simulated bot claims; with modeled step-up outcomes, **94.06%**, at **0.99%** hard human false-block rate.
4. **Contextual Sponsor-Ask Policy & Unit Economics (`impact_simulator.json`, 4.2 KiB):** 5-fold cross-fitted IPS & Doubly Robust (DR) off-policy evaluation on simulated logs, plus an interactive 1,000-MAU unit-economics calculator (modeled **95.6%–96.7%** share to shelters vs. 45.2%–84.3% for an illustrative cloud LLM/Vision API stack).

## Verified Cross-Validation Metrics

| Model | Validation Scheme | Primary Metric | Baseline | Export Size |
|---|---|---|---|---:|
| Model 1: `adoption_ranker` | 5-Fold StratifiedGroupKFold (`RescuerID`) | ROC-AUC **0.7470**, ECE **0.0066**, Top-20% Lift **2.04×** | Simple LR: AUC 0.6550, Lift 1.46× | 30.53 KiB |
| Model 2: `pawpularity_scorer` | 5-Fold StratifiedKFold (9,912 photos) | Canvas Blend RMSE **20.4711** (R² **0.0116**) | Constant Mean: 20.5912; Meta Ridge: 20.5925 | 19.85 KiB |
| Model 3: `abuse_filter` | 5-Fold StratifiedKFold + held-out simulated archetypes | ROC-AUC **0.9913**, Simulated Leakage Stopped **94.06%** @ 0.99% hard FPR | Rate-Limit + Honeypot: AUC 0.8481 | 25.02 KiB |
| Model 4: `impact_simulator` | 5-Fold Cross-Fitted IPS & Doubly Robust OPE | DR **$0.1556/session** [95% CI $0.1327–$0.1780] | Random: $0.0814; Fixed $5: $0.1487 | 4.17 KiB |

**Total client-side model bundle:** `81,481 bytes` (**79.57 KiB**). 1,000 combined inference iterations across Models 1–3 on extracted features: about **7–8 ms** in headless Chrome (`~0.007–0.008 ms` per iteration).

## Run Locally
```bash
python3 -m http.server 8000 --directory docs
# Open http://localhost:8000
```

## AI-Assisted Development Disclosure
AI-assisted coding tools, an AI image generator (for the 8 original demo pet portraits), and neural text-to-speech narration (demo video) were used during development and documentation (estimated total development tool cost < $10). **No paid AI APIs or LLMs are called at runtime** in the deployed Pawprint application ($0.00 inference cost per 1,000 MAU).
