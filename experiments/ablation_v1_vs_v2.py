"""Which v2 change moved the RSF C-index? Same folds/seed, same RSF; toggle cohort, post-op SVA, and imputation."""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import concordance_index_censored
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from models_v2 import rsf_factory
warnings.filterwarnings("ignore")

def registry_v1():
    df = pv.load_registry()
    df["REVERIFIED ASD"] = df["REVERIFIED ASD"].fillna(0).astype(int)
    df["time_surv"] = np.where(df["REVERIFIED ASD"] == 1, df["Time Until ASD Diagnosis (months)"], df["Time Without_ASD (months)"])
    return df.dropna(subset=["time_surv"]).reset_index(drop=True)

def run(df, with_sva, impute, label):
    feats = pv.FULL_FEATURES + (["post SVA"] if with_sva else [])
    pv.NUMERIC_BAK = getattr(pv, "NUMERIC_BAK", list(pv.NUMERIC))
    pv.NUMERIC[:] = pv.NUMERIC_BAK + (["post SVA"] if with_sva else [])
    X = pv.encode(df, feats)
    num = [c for c in pv.NUMERIC if c in X.columns]
    if impute == "zero":
        X[num] = X[num].fillna(0.0)          # v1 behaviour: global fillna(0), no indicators
    t = df["time_surv"].astype(float).values; e = df["REVERIFIED ASD"].values.astype(int)
    skf = StratifiedKFold(10, shuffle=True, random_state=42); oof = np.full(len(df), np.nan); folds = []
    for tr, te in skf.split(X.values, e):
        pp = pv.Preprocessor().fit(X.iloc[tr]); m = rsf_factory().fit(pp.transform(X.iloc[tr]), t[tr], e[tr])
        oof[te] = m.predict_risk(pp.transform(X.iloc[te])); folds.append(concordance_index_censored(e[te].astype(bool), t[te], oof[te])[0])
    c = concordance_index_censored(e.astype(bool), t, oof)[0]
    print(f"{label:55s} n={len(df)} pooled C={c:.3f}  fold mean={np.mean(folds):.3f} ± {np.std(folds, ddof=1):.3f}", flush=True)
    return {"label": label, "n": int(len(df)), "pooled_c": float(c), "fold_mean": float(np.mean(folds)), "fold_sd": float(np.std(folds, ddof=1))}

v1 = registry_v1(); v2, _ = pv.load_cohort()
out = [
    run(v1, True,  "zero",   "A  v1: 546, with SVA, zero-fill (= first submission)"),
    run(v2, True,  "zero",   "B  538 cohort, with SVA, zero-fill"),
    run(v1, False, "zero",   "C  546, SVA dropped, zero-fill"),
    run(v1, True,  "median", "D  546, with SVA, median + indicators"),
    run(v2, False, "zero",   "E  538, SVA dropped, zero-fill"),
    run(v2, True,  "median", "F  538, with SVA, median + indicators"),
    run(v1, False, "median", "G  546, SVA dropped, median + indicators"),
    run(v2, False, "median", "H  v2: 538, SVA dropped, median + indicators (= v9)"),
]
json.dump(out, open(Path(__file__).parent / "ablation_v1_vs_v2.json", "w"), indent=2)
