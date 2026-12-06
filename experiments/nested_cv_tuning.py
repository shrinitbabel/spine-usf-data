"""
Nested cross-validation: tune feature representation + hyperparameters INSIDE each training fold,
evaluate on the held-out fold. The outer pooled OOF C-index is therefore an honest estimate of the
tuned pipeline (no selection on test data).

Representations (built per fold, same exclusions/imputation as pipeline_v2):
  pca3  : continuous block standardised and compressed to 3 PCs (v1/v2 choice)
  raw   : continuous block kept as individual standardised columns
  x text/notext : keep or drop the one-hot free-text operative description dummies
Learners and grids:
  RSF : min_samples_leaf {3, 6, 12, 20} x max_features {sqrt, 0.2, 0.4}, 300 trees
  XGB : max_depth {2, 3} x rounds {150, 300} x min_child_weight {5, 10}, eta 0.05, Cox objective
Outputs: experiments/nested_cv_tuning.json (+ per-outer-fold choices), console summary.
"""
from __future__ import annotations
import sys, json, time, warnings, itertools
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
from sksurv.ensemble import RandomSurvivalForest
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from models_v2 import XGBCox, SksurvWrapper
warnings.filterwarnings("ignore")
SEED = 42; EXP = pv.EXP
TEXT_COLS = ["Case/Type of Surgery", "Additional Procedures w/in surgery"]


class Prep:
    """Per-fold preprocessing: median imputation + indicators, rare drop, scaling, optional PCA."""
    def __init__(self, use_pca): self.use_pca = use_pca
    def fit(self, X):
        self.num = [c for c in pv.NUMERIC if c in X.columns]
        self.ind = [c for c in pv.IMPUTABLE if c in X.columns and X[c].isna().any()]
        self.med = X[self.num].median(); Xi = self._imp(X)
        binary = [c for c in Xi.columns if c not in self.num and set(np.unique(Xi[c])) <= {0.0, 1.0}]
        rare = [c for c in binary if Xi[c].sum() < 5]
        self.keep = [c for c in Xi.columns if c not in rare]; self.numk = [c for c in self.num if c in self.keep]
        self.rest = [c for c in self.keep if c not in self.numk]
        self.sc = StandardScaler().fit(Xi[self.numk].values)
        self.pca = PCA(n_components=min(3, len(self.numk)), random_state=SEED).fit(self.sc.transform(Xi[self.numk].values)) if self.use_pca else None
        return self
    def _imp(self, X):
        Xi = X.copy()
        for c in self.ind: Xi[f"{c}__missing"] = Xi[c].isna().astype(float)
        for c in self.num: Xi[c] = Xi[c].fillna(self.med[c])
        return Xi
    def transform(self, X):
        Xi = self._imp(X)
        for c in self.keep:
            if c not in Xi.columns: Xi[c] = 0.0
        z = self.sc.transform(Xi[self.numk].values)
        if self.use_pca: z = self.pca.transform(z)
        return np.concatenate([Xi[self.rest].astype(float).values, z], axis=1)


def make_model(family, cfg):
    if family == "RSF":
        return SksurvWrapper(RandomSurvivalForest(n_estimators=300, min_samples_split=4, min_samples_leaf=cfg["leaf"],
                                                  max_features=cfg["mf"], n_jobs=1, random_state=SEED))
    return XGBCox(rounds=cfg["rounds"], max_depth=cfg["depth"], min_child_weight=cfg["mcw"], eta=0.05, nthread=1)


REPS = [(pca, text) for pca in (True, False) for text in (True, False)]
GRID = {"RSF": [{"leaf": l, "mf": m} for l in (3, 6, 12, 20) for m in ("sqrt", 0.2, 0.4)],
        "XGB": [{"depth": d, "rounds": r, "mcw": w} for d in (2, 3) for r in (150, 300) for w in (5, 10)]}


def encode_rep(df, text):
    feats = [c for c in pv.FULL_FEATURES if text or c not in TEXT_COLS]
    return pv.encode(df, feats)


def inner_score(Xall, t, e, tr_idx, family, cfg, pca):
    """5-fold inner CV on the outer-training rows; returns pooled inner OOF C."""
    Xtr = Xall.iloc[tr_idx]; ttr, etr = t[tr_idx], e[tr_idx]
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED); oof = np.full(len(tr_idx), np.nan)
    for a, b in skf.split(Xtr.values, etr):
        pp = Prep(pca).fit(Xtr.iloc[a]); m = make_model(family, cfg).fit(pp.transform(Xtr.iloc[a]), ttr[a], etr[a])
        oof[b] = m.predict_risk(pp.transform(Xtr.iloc[b]))
    return concordance_index_censored(etr.astype(bool), ttr, oof)[0]


def main():
    df, flow = pv.load_cohort(); t = df["time_surv"].values; e = df[pv.EVENT_COL].values.astype(int)
    Xs = {text: encode_rep(df, text) for text in (True, False)}
    outer = StratifiedKFold(10, shuffle=True, random_state=SEED)
    results = {}
    for family in ("RSF", "XGB"):
        t0 = time.time(); oof = np.full(len(df), np.nan); choices = []
        for k, (tr, te) in enumerate(outer.split(Xs[True].values, e), 1):
            jobs = [(pca, text, cfg) for (pca, text) in REPS for cfg in GRID[family]]
            scores = Parallel(n_jobs=4, backend="loky")(delayed(inner_score)(Xs[text], t, e, tr, family, cfg, pca) for (pca, text, cfg) in jobs)
            best = jobs[int(np.argmax(scores))]; pca, text, cfg = best
            pp = Prep(pca).fit(Xs[text].iloc[tr]); m = make_model(family, cfg).fit(pp.transform(Xs[text].iloc[tr]), t[tr], e[tr])
            oof[te] = m.predict_risk(pp.transform(Xs[text].iloc[te]))
            cf = concordance_index_censored(e[te].astype(bool), t[te], oof[te])[0]
            choices.append({"fold": k, "pca": pca, "text": text, **cfg, "inner_c": float(max(scores)), "outer_fold_c": float(cf)})
            print(f"[{family}] outer fold {k:2d}: chose pca={pca} text={text} {cfg} inner C={max(scores):.3f} -> outer C={cf:.3f} ({time.time()-t0:.0f}s)", flush=True)
        c = concordance_index_censored(e.astype(bool), t, oof)[0]
        y = Surv.from_arrays(e.astype(bool), t); auc, _ = cumulative_dynamic_auc(y, y, oof, np.array([12., 24., 36.]))
        rng = np.random.default_rng(SEED); bc = []
        for _ in range(1000):
            i = rng.integers(0, len(df), len(df)); bc.append(concordance_index_censored(e[i].astype(bool), t[i], oof[i])[0])
        fold_c = [c_["outer_fold_c"] for c_ in choices]
        results[family] = {"nested_pooled_oof_c": float(c), "c_95ci": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                           "fold_mean": float(np.mean(fold_c)), "fold_sd": float(np.std(fold_c, ddof=1)),
                           "auc_12_24_36": [float(a) for a in auc], "choices": choices, "seconds": round(time.time() - t0)}
        np.save(EXP / f"nested_oof_{family}.npy", oof)
        print(f"\n=== {family}: nested pooled OOF C = {c:.3f} (95% CI {results[family]['c_95ci'][0]:.3f}-{results[family]['c_95ci'][1]:.3f}); "
              f"fold mean {np.mean(fold_c):.3f} ± {np.std(fold_c, ddof=1):.3f}; AUC12/24/36 = {auc.round(3)}\n", flush=True)
    json.dump(results, open(EXP / "nested_cv_tuning.json", "w"), indent=2)
    print("saved ->", EXP / "nested_cv_tuning.json")


if __name__ == "__main__":
    main()
