"""
Original 546-patient cohort, post-op SVA removed, same RSF / folds / PCA(3) pipeline as v1.
Compare missing-data handling for the continuous alignment variables, all fit INSIDE each training fold:
  zero      : fillna(0) before scaling (original v1 behaviour)
  mice      : single MICE imputation (IterativeImputer, BayesianRidge, 10 iterations)
  mice_ind  : MICE + missingness indicators
  mice_m5   : multiple imputation, m = 5 posterior draws, RSF fit on each, risk averaged
Pooled out-of-fold C-index with 1,000-sample bootstrap 95% CI, and pooled time-dependent AUC.
Output: experiments/mice_v1_cohort.json
"""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from models_v2 import rsf_factory
warnings.filterwarnings("ignore")
SEED = 42

df = pv.load_registry()
df["REVERIFIED ASD"] = df["REVERIFIED ASD"].fillna(0).astype(int)
df["time_surv"] = np.where(df["REVERIFIED ASD"] == 1, df["Time Until ASD Diagnosis (months)"], df["Time Without_ASD (months)"])
df = df.dropna(subset=["time_surv"]).reset_index(drop=True)
t = df["time_surv"].astype(float).values; e = df["REVERIFIED ASD"].values.astype(int)
X = pv.encode(df, pv.FULL_FEATURES)                      # FULL_FEATURES has no post-op SVA
num = [c for c in pv.NUMERIC if c in X.columns]
text_dummies = [c for c in X.columns if c.startswith(("Case/Type of Surgery_", "Additional Procedures w/in surgery_"))]
imp_cols = [c for c in X.columns if c not in text_dummies]  # predictors used by the imputer
print("cohort", len(df), "events", e.sum(), "| encoded", X.shape, "| missing per numeric:",
      {c: int(X[c].isna().sum()) for c in num if X[c].isna().any()}, flush=True)
FOLDS = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X.values, e))


def mice_fill(Xtr, Xte, seed, posterior=False, indicators=False):
    imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, sample_posterior=posterior, random_state=seed, skip_complete=True)
    imp.fit(Xtr[imp_cols])
    A, B = Xtr.copy(), Xte.copy()
    if indicators:
        for c in num:
            if Xtr[c].isna().any():
                A[f"{c}__miss"] = Xtr[c].isna().astype(float); B[f"{c}__miss"] = Xte[c].isna().astype(float)
    A[imp_cols] = imp.transform(Xtr[imp_cols]); B[imp_cols] = imp.transform(Xte[imp_cols])
    return A, B


def fit_predict(A, B, tr):
    pp = pv.Preprocessor().fit(A)          # no NaN left -> rare drop + scaling + PCA(3), as in v1
    return rsf_factory().fit(pp.transform(A), t[tr], e[tr]).predict_risk(pp.transform(B))


def evaluate(name, oof):
    c = concordance_index_censored(e.astype(bool), t, oof)[0]
    rng = np.random.default_rng(SEED)
    bc = [concordance_index_censored(e[i].astype(bool), t[i], oof[i])[0] for i in (rng.integers(0, len(t), len(t)) for _ in range(1000))]
    y = Surv.from_arrays(e.astype(bool), t); auc, _ = cumulative_dynamic_auc(y, y, oof, np.array([12., 24., 36.]))
    folds = [concordance_index_censored(e[te].astype(bool), t[te], oof[te])[0] for _, te in FOLDS]
    r = {"pooled_c": float(c), "ci95": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
         "fold_mean": float(np.mean(folds)), "fold_sd": float(np.std(folds, ddof=1)), "auc_12_24_36": [float(a) for a in auc]}
    print(f"{name:42s} C={c:.3f} ({r['ci95'][0]:.3f}-{r['ci95'][1]:.3f})  fold {r['fold_mean']:.3f} ± {r['fold_sd']:.3f}  AUC12/24/36 {np.round(auc, 3)}", flush=True)
    return r


res = {}
for name in ["zero", "mice", "mice_ind", "mice_m5"]:
    oof = np.full(len(df), np.nan)
    for tr, te in FOLDS:
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        if name == "zero":
            A, B = Xtr.copy(), Xte.copy(); A[num] = A[num].fillna(0.0); B[num] = B[num].fillna(0.0)
            oof[te] = fit_predict(A, B, tr)
        elif name in ("mice", "mice_ind"):
            A, B = mice_fill(Xtr, Xte, SEED, indicators=(name == "mice_ind")); oof[te] = fit_predict(A, B, tr)
        else:
            preds = []
            for m in range(5):
                A, B = mice_fill(Xtr, Xte, SEED + m, posterior=True)
                preds.append(pd.Series(fit_predict(A, B, tr)).rank().values)
            oof[te] = np.mean(preds, axis=0)
    res[name] = evaluate({"zero": "zero-fill (original), no SVA", "mice": "MICE single imputation, no SVA",
                          "mice_ind": "MICE + missing indicators, no SVA", "mice_m5": "MICE m=5 (rank-averaged), no SVA"}[name], oof)
json.dump(res, open(pv.EXP / "mice_v1_cohort.json", "w"), indent=2)
