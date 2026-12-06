# spine-usf-data

ML pipeline and FastAPI backend for predicting radiographic Adjacent Segment Degeneration (ASD) after lateral lumbar interbody fusion. Single-institution USF registry: 546 consecutive patients, 122 ASD events (22.3%), no exclusions.

The deployed app is a Random Survival Forest (RSF) over a 47-source-variable perioperative feature set (post-op SVA removed: recorded in 17 patients). Final pipeline (v3, `experiments/run_v3_pipeline.py`): multiple imputation by chained equations (m = 5) fit inside each training fold, one-hot free-text surgery descriptions, 12 continuous numerics PCA-reduced to 3 components. Honest 10-fold CV, pooled out-of-fold: **C = 0.600 (95% bootstrap CI 0.536-0.662)**, time-dependent AUC 0.613 at 12 months and 0.617 at 24 months, ECE @ 12 months = 0.059. Fifteen survival learners were benchmarked (`experiments/v3_benchmark.json`); clinical-utility metrics are in `experiments/clinical_metrics_v3.json`.

Exploratory analyses that were NOT adopted are archived locally (gitignored): `archive/v1_546/` (original zero-fill pipeline) and `archive/v2_538/` (538-patient median-imputation reanalysis).

## Deployed app

| Layer | Stack | URL |
|---|---|---|
| Backend (this repo) | FastAPI + sksurv + DeepSurv on Render | `<https://spine-usf-data.onrender.com/docs>` |
| Frontend (separate repo) | Next.js on Vercel | `<babels.ai/spine-asd>` |


## Quick start

```bash
# Python 3.11.9 (pinned in .python-version)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run the API locally on :10000
bash start.sh
# or:
uvicorn app:app --host 0.0.0.0 --port 10000 --reload
```

Health check: `GET http://localhost:10000/healthz` → `{"status":"ok", ...}`

## Repo layout

```
.
├── app.py                          # FastAPI backend (deployed to Render)
├── start.sh                        # One-line uvicorn launcher
├── requirements.txt                # Python deps (numpy<2, sksurv, pycox, shap 0.45.1, …)
├── .python-version                 # 3.11.9 (Render reads this)
│
├── Lateral Data 2014-2022.xlsx     # Original source spreadsheet (USF)
├── uncleaned_data.csv              # Excel-extracted raw CSV
├── data cleaning.ipynb             # Raw → cleaned_data.csv (numeric coercion,
│                                   #   dx flag extraction, level encoding, etc.)
├── cleaned_data.csv                # Modeling-ready ANALYTIC cohort (538 × 116) written by run_v2_pipeline.py
├── cleaned_data_registry_546.csv   # Full registry before exclusions (input to pipeline_v2.load_registry)
├── train_deepsurv.py               # Standalone DeepSurv trainer
│
├── models/
│   ├── rsf_bundle.pkl              # Deployed RSF + scaler + PCA + feature_columns
│   └── deepsurv_bundle.pkl         # Deployed DeepSurv (Cox-PH NN via pycox)
│
├── experiments/                    # Training, CV, calibration, explainability
│   ├── pipeline_v2.py              # v2 cohort exclusions + within-fold preprocessing (single source of truth)
│   ├── models_v2.py                # Uniform wrappers for 15 survival learners (sksurv, xgboost, pycox)
│   ├── run_v2_pipeline.py          # Regenerates ALL result files + both bundles + SHAP cache (v2)
│   ├── figures_v2.py               # fig13 (all learners) and fig07 (AUC with bootstrap CI)
│   ├── flow_diagram_v2.py          # Supplemental Figure 1 participant flow
│   ├── sensitivity_reviewer_response.py  # v1 reviewer-response sensitivity analyses (superseded by v2_sensitivity.json)
│   ├── fix_levels_and_retrain.py   # Re-derive level columns from uncleaned_data
│   │                               #   and retrain the deployed bundles
│   ├── honest_cv.py                # Honest 10-fold stratified CV across 5 base models
│   ├── extended_models.py          # RSF/GBSA/Coxnet/CWGB/DeepSurv comparison + ensembles
│   ├── calibration_ensemble.py     # IBS, ECE @ 12/24/36/48/60 mo, isotonic calibration
│   ├── generate_paper_figures.py   # Builds fig01–fig30 manuscript figures
│   ├── shap_dependence_plots.py    # PCA × clinical interaction dependence plots
│   ├── shap_summary_publication.py # Beeswarm + global bar SHAP figures
│   ├── survshap_analysis.py        # Time-dependent SHAP (survSHAP(t)) — fig32–fig33
│   ├── survshap_rank_shift.py      # Rank-shift / early-vs-late driver — fig35–fig37
│   ├── survshap_checkpoint.npz     # Resumable per-patient checkpoint for survSHAP
│   ├── survshap_global_importance.csv          # Time-averaged |SHAP| per feature
│   ├── survshap_early_vs_late_summary.csv      # Rank shift 12mo→60mo summary
│   ├── shap_values_cohort.npz      # Cached static SHAP values
│   ├── fold_metrics.csv            # Per-fold C-index / AUC / IBS
│   ├── results.json                # honest_cv summary
│   ├── extended_results.json       # extended_models summary
│   ├── calibration_results.json    # calibration_ensemble summary
│   ├── calibration_bins_*.csv      # Calibration curve bins per model
│   ├── preset_preds.csv            # Predictions for low/med/high preset patients
│   ├── test_all_endpoints.py       # End-to-end FastAPI smoke test
│   └── test_deepsurv_endpoint.py   # DeepSurv endpoint smoke test
│
├── figures/                        # 36 manuscript-ready figures (fig01–fig37)
│
└── archive/                        # gitignored — superseded scripts/notebooks/models
                                    #   kept locally for reference; not pushed
```

## Reproducing the model from scratch

```bash
# 1. Excel → uncleaned_data.csv  (one-off; already in repo)
# 2. Raw → modeling-ready dataset
jupyter nbconvert --to notebook --execute "data cleaning.ipynb"

# 3. (v1 only) experiments/fix_levels_and_retrain.py patched level columns and retrained v1 bundles.
#    It asserts len(cleaned)==len(uncleaned) and must NOT be run after the v2 exclusions.

# 4. v2: exclusions, within-fold imputation, 15-learner CV, sensitivity analyses, bundles, SHAP cache
python experiments/run_v3_pipeline.py        # FINAL: 546 cohort, MICE m=5, 15 learners, sensitivity, bundles, SHAP (~30 min)
python experiments/clinical_metrics_v3.py     # risk tertiles, IPA, calibration slope, decision curves
python experiments/survshap_parallel_v2.py 8 && python experiments/survshap_analysis.py
python experiments/compose_manuscript_figures.py
python experiments/figures_v2.py
python experiments/flow_diagram_v2.py

# 5. Regenerate manuscript figures
python experiments/generate_paper_figures.py
python experiments/shap_summary_publication.py
python experiments/shap_dependence_plots.py

# 6. (optional, ~85 min) Time-dependent SHAP analysis
python -u experiments/survshap_analysis.py        # resumable via checkpoint
python experiments/survshap_rank_shift.py
```

## API reference (for external validation)

All endpoints accept JSON. Example payload schema is in `app.py` → `class PatientInput`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/healthz` | GET | Liveness check |
| `/model-info` | GET | Feature names, model version, training cohort size |
| `/predict/asd` | POST | RSF risk score + survival curve |
| `/predict/asd/deepsurv` | POST | DeepSurv risk score + survival curve |
| `/predict/asd/ensemble` | POST | Convex ensemble of RSF + DeepSurv |
| `/predict/asd/explain` | POST (SSE) | Streaming static SHAP feature attributions (~5–12s first call, ~0.6s after) |
| `/predict/asd/survshap` | POST (SSE) | Streaming time-dependent SHAP (survSHAP(t)) at 12/24/36/48/60 mo. `?mode=fast` (B=5, ~15–25s) or `?mode=publication` (B=25, ~60–90s, default fast). Emits `preview` (static SHAP) → `computing` (per-batch refinements) → `ready` |

### Minimal prediction example

```python
import requests
URL = "<RENDER_URL>/predict/asd"   # or http://localhost:10000

payload = {
    "Sex": 0, "Age": 65, "BMI": 28.5,
    "prior_back_surgeries": 1,
    "dx_spondylolisthesis": 1, "dx_stenosis": 1,
    "T12_L1": 0, "L1_L2": 0, "L2_L3": 0, "L3_L4": 1, "L4_L5": 1, "L5_S1": 0,
    "Perc_screws": 1, "Open": 0,
    "Average_PI": 55, "PI_LL_angle_mismatch": 12,
    "post_PI": 53, "post_PT": 22, "post_LL": 41, "post_SVA": 35,
    # … see app.py:PatientInput for the complete field list
}

r = requests.post(URL, json=payload).json()
print(r["risk_score"], r["survival_curve"][:5])
```

## External validation guidance

If validating this model:

1. Match the input schema. All field names, units, and binary encodings are documented in `app.py:PatientInput`. Spinopelvic measurements (PI, PT, SS, LL, SVA, PI-LL mismatch) must be in degrees / millimeters as defined by the SRS-Schwab convention.
2. Run predictions one of two ways:
   - Hosted API (no setup): POST patient records to the deployed Render endpoint above.
   - Local re-fit: clone the repo, run `pip install -r requirements.txt`, load `models/rsf_bundle.pkl` directly, and call `bundle["model"].predict(X)` after applying `bundle["scaler"]` and `bundle["pca"]` to the 13 continuous numerics.
3. Score w concordance-index, time-dependent AUC, and integrated Brier score @ 12/24/36/48/60 months. Reference numbers from the USF cohort (honest CV) are in `experiments/results.json` and `experiments/calibration_results.json`.
4. Known limitations: single-center cohort, 22.3% event rate, reverse-KM median follow-up 12 months, half of the events documented within 6 months of surgery (6-month landmark C-index 0.588, 95% CI 0.500-0.667). Calibration is reliable at 12–24 months; AUC confidence intervals include 0.5 from 48 months onward.

## Citing this work
to be added....

## License

See `LICENSE`.
