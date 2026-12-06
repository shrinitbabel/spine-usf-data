"""
Nested CV, round 2: the candidate pipeline components that looked promising in exploration are now selected
INSIDE each training fold, so the outer estimate is honest.

Fixed design (decided a priori on domain grounds, not tuned on test folds):
  * extended perioperative variables + construct features parsed from the operative text
  * free-text one-hot dummies removed (hundreds of near-unique strings)
  * continuous variables kept as individual standardised columns (no PCA)
Inner 5-fold search (per outer training fold):
  * feature selection: none | permutation-importance top 50% | permutation top 30% | Boruta (XGBoost on 24-mo label)
  * RSF: min_samples_leaf {3, 6, 12, 20} x max_features {sqrt, 0.2, 0.4}
Also: repeated outer CV with 3 different fold seeds to show stability of the nested estimate.
Outputs: experiments/nested_cv_v3.json
"""
from __future__ import annotations
import sys, json, time, warnings, re
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc
from sksurv.util import Surv
from sksurv.ensemble import RandomSurvivalForest
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from models_v2 import SksurvWrapper
warnings.filterwarnings("ignore")
SEED = 42; EXP = pv.EXP
TEXT_COLS = ["Case/Type of Surgery", "Additional Procedures w/in surgery"]
LV = {"t1": 1, "t2": 2, "t3": 3, "t4": 4, "t5": 5, "t6": 6, "t7": 7, "t8": 8, "t9": 9, "t10": 10, "t11": 11, "t12": 12,
      "l1": 13, "l2": 14, "l3": 15, "l4": 16, "l5": 17, "s1": 18, "sacrum": 18, "pelvis": 19, "iliac": 19, "ilium": 19}
CF = ["uiv_level", "liv_level", "construct_total_levels", "uiv_thoracic", "liv_pelvis", "crosses_tl_junction", "has_tlif", "has_alif", "n_llif_levels_text"]


def parse_construct(txt):
    s = str(txt).lower().replace("–", "-")
    levels = [LV[m] for m in re.findall(r"\b(t1[0-2]|t[1-9]|l[1-5]|s1|sacrum|pelvis|iliac|ilium)\b", s)]
    uiv = min(levels) if levels else np.nan; liv = max(levels) if levels else np.nan
    return {"uiv_level": uiv, "liv_level": liv, "construct_total_levels": (liv - uiv) if levels else np.nan,
            "uiv_thoracic": float(uiv <= 12) if levels else np.nan, "liv_pelvis": float(liv >= 18) if levels else np.nan,
            "crosses_tl_junction": float(uiv <= 12 and liv >= 13) if levels else np.nan,
            "has_tlif": float(bool(re.search(r"\btlif\b", s))), "has_alif": float(bool(re.search(r"\balif\b", s))),
            "n_llif_levels_text": float(len(re.findall(r"\b(?:x|l)lif\b", s)))}


def build_frame():
    df, _ = pv.load_cohort()
    cf = pd.DataFrame([parse_construct(a + " " + b) for a, b in zip(df["Case/Type of Surgery"].astype(str), df["Additional Procedures w/in surgery"].astype(str))])
    for c in CF: df[c] = cf[c].values
    pv.IMPUTABLE[:] = list(dict.fromkeys(pv.IMPUTABLE + ["uiv_level", "liv_level", "construct_total_levels"]))
    pv.NUMERIC[:] = list(dict.fromkeys(pv.NUMERIC + ["uiv_level", "liv_level", "construct_total_levels", "n_llif_levels_text"]))
    feats = [c for c in pv.FULL_FEATURES if c not in TEXT_COLS] + pv.EXT_FEATURES + CF
    return df, pv.encode(df, feats)


class Prep(pv.Preprocessor):
    """median+indicator imputation, rare drop, standardise continuous (no PCA)."""
    def __init__(self): super().__init__(n_pca=0)


def rsf(cfg): return SksurvWrapper(RandomSurvivalForest(n_estimators=300, min_samples_split=4, min_samples_leaf=cfg["leaf"],
                                                         max_features=cfg["mf"], n_jobs=1, random_state=SEED))


def select_perm(Xtr, ttr, etr, frac):
    a, b = train_test_split(np.arange(len(Xtr)), test_size=0.3, random_state=SEED, stratify=etr)
    m = rsf({"leaf": 12, "mf": "sqrt"}).fit(Xtr[a], ttr[a], etr[a]); base = concordance_index_censored(etr[b].astype(bool), ttr[b], m.predict_risk(Xtr[b]))[0]
    rng = np.random.default_rng(SEED); imp = np.zeros(Xtr.shape[1])
    for j in range(Xtr.shape[1]):
        Xp = Xtr[b].copy(); Xp[:, j] = rng.permutation(Xp[:, j]); imp[j] = base - concordance_index_censored(etr[b].astype(bool), ttr[b], m.predict_risk(Xp))[0]
    k = max(5, int(frac * Xtr.shape[1])); return np.sort(np.argsort(-imp)[:k])


def select_boruta(Xtr, ttr, etr, frac=None):
    from boruta import BorutaPy
    from sklearn.ensemble import RandomForestClassifier
    ev = (etr.astype(bool) & (ttr <= 24)); ok = ev | (ttr > 24)   # 24-month label on evaluable rows
    rf = RandomForestClassifier(n_estimators=300, max_depth=5, class_weight="balanced", n_jobs=1, random_state=SEED)
    b = BorutaPy(rf, n_estimators="auto", max_iter=50, random_state=SEED, verbose=0).fit(Xtr[ok], ev[ok].astype(int))
    keep = np.where(b.support_ | b.support_weak_)[0]
    return keep if len(keep) >= 5 else np.arange(Xtr.shape[1])


SELECTORS = {"none": None, "perm50": lambda X, t, e: select_perm(X, t, e, 0.5), "perm30": lambda X, t, e: select_perm(X, t, e, 0.3), "boruta": select_boruta}
GRID = [{"leaf": l, "mf": m} for l in (3, 6, 12, 20) for m in ("sqrt", 0.2, 0.4)]


def inner_score(X, t, e, tr, sel_name, cfg):
    Xtr = X.iloc[tr]; ttr, etr = t[tr], e[tr]; oof = np.full(len(tr), np.nan)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr.values, etr):
        pp = Prep().fit(Xtr.iloc[a]); Xa, Xb = pp.transform(Xtr.iloc[a]), pp.transform(Xtr.iloc[b])
        if SELECTORS[sel_name] is not None:
            k = SELECTORS[sel_name](Xa, ttr[a], etr[a]); Xa, Xb = Xa[:, k], Xb[:, k]
        oof[b] = rsf(cfg).fit(Xa, ttr[a], etr[a]).predict_risk(Xb)
    return concordance_index_censored(etr.astype(bool), ttr, oof)[0]


def nested(X, t, e, outer_seed):
    oof = np.full(len(X), np.nan); choices = []; t0 = time.time()
    for k, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=outer_seed).split(X.values, e), 1):
        jobs = [(s, cfg) for s in SELECTORS for cfg in GRID]
        scores = Parallel(n_jobs=4, backend="loky")(delayed(inner_score)(X, t, e, tr, s, cfg) for s, cfg in jobs)
        s, cfg = jobs[int(np.argmax(scores))]
        pp = Prep().fit(X.iloc[tr]); Xa, Xb = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te])
        if SELECTORS[s] is not None:
            kk = SELECTORS[s](Xa, t[tr], e[tr]); Xa, Xb = Xa[:, kk], Xb[:, kk]
        oof[te] = rsf(cfg).fit(Xa, t[tr], e[tr]).predict_risk(Xb)
        cf = concordance_index_censored(e[te].astype(bool), t[te], oof[te])[0]
        choices.append({"fold": k, "selector": s, **cfg, "inner_c": float(max(scores)), "outer_fold_c": float(cf), "n_features": int(Xa.shape[1])})
        print(f"[seed {outer_seed}] fold {k:2d}: {s:7s} {cfg} inner={max(scores):.3f} outer={cf:.3f} p={Xa.shape[1]} ({time.time()-t0:.0f}s)", flush=True)
    return oof, choices


def main():
    df, X = build_frame(); t = df["time_surv"].values; e = df[pv.EVENT_COL].values.astype(int)
    print("frame", X.shape, flush=True)
    out = {"design": "ext+construct features, no free-text dummies, raw standardised continuous; inner search over selector x RSF grid", "seeds": {}}
    y = Surv.from_arrays(e.astype(bool), t); rng = np.random.default_rng(SEED)
    for seed in (42, 7, 2026):
        oof, choices = nested(X, t, e, seed)
        c = concordance_index_censored(e.astype(bool), t, oof)[0]
        bc = [concordance_index_censored(e[i].astype(bool), t[i], oof[i])[0] for i in (rng.integers(0, len(t), len(t)) for _ in range(1000))]
        auc, _ = cumulative_dynamic_auc(y, y, oof, np.array([12., 24., 36.]))
        out["seeds"][seed] = {"nested_pooled_oof_c": float(c), "c_95ci": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                              "fold_mean": float(np.mean([c_["outer_fold_c"] for c_ in choices])), "auc_12_24_36": [float(a) for a in auc], "choices": choices}
        np.save(EXP / f"nested_v3_oof_seed{seed}.npy", oof)
        print(f"=== seed {seed}: nested pooled OOF C = {c:.3f} (95% CI {out['seeds'][seed]['c_95ci'][0]:.3f}-{out['seeds'][seed]['c_95ci'][1]:.3f}) AUC12/24/36={auc.round(3)}", flush=True)
        json.dump(out, open(EXP / "nested_cv_v3.json", "w"), indent=2)
    cs = [v["nested_pooled_oof_c"] for v in out["seeds"].values()]
    out["mean_over_seeds"] = float(np.mean(cs)); json.dump(out, open(EXP / "nested_cv_v3.json", "w"), indent=2)
    print("mean over seeds:", np.mean(cs).round(3), "->", EXP / "nested_cv_v3.json")


if __name__ == "__main__":
    main()
