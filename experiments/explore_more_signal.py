"""
Exploration of additional signal, all evaluated with the SAME honest 10-fold split (seed 42), pooled OOF C-index.
  1. construct features parsed from the free-text operative description (UIV thoracic, extends to pelvis/sacrum,
     posterior construct length, crosses thoracolumbar junction, TLIF/ALIF at L5-S1, number of LLIF levels from text)
  2. discrete-time (person-period) gradient boosting: monthly intervals, logistic hazard with XGBoost
  3. within-fold synthetic augmentation of the training data (SMOTE-style interpolation between same-outcome
     neighbours, labels interpolated) before fitting RSF
  4. inner-CV feature selection by permutation importance before RSF
Outputs: experiments/explore_more_signal.json
"""
from __future__ import annotations
import sys, json, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import concordance_index_censored
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from models_v2 import rsf_factory, XGBCox
warnings.filterwarnings("ignore")
SEED = 42
df, _ = pv.load_cohort(); t = df["time_surv"].values; e = df[pv.EVENT_COL].values.astype(int)
FOLDS = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(np.zeros(len(df)), e))
res = {}


def pooled(oof): return float(concordance_index_censored(e.astype(bool), t, oof)[0])


def cv_rsf(X, label, prep_kw=None, aug=None, select=None):
    oof = np.full(len(df), np.nan)
    for tr, te in FOLDS:
        pp = pv.Preprocessor(**(prep_kw or {})).fit(X.iloc[tr]); Xtr, Xte = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te]); ttr, etr = t[tr], e[tr]
        if select:
            keep = select(Xtr, ttr, etr); Xtr, Xte = Xtr[:, keep], Xte[:, keep]
        if aug:
            Xtr, ttr, etr = aug(Xtr, ttr, etr)
        oof[te] = rsf_factory().fit(Xtr, ttr, etr).predict_risk(Xte)
    c = pooled(oof); res[label] = c; print(f"{label:70s} C={c:.3f}", flush=True); return oof


# ---------------------------------------------------------------- 1. construct features from text
LV = {"t1": 1, "t2": 2, "t3": 3, "t4": 4, "t5": 5, "t6": 6, "t7": 7, "t8": 8, "t9": 9, "t10": 10, "t11": 11, "t12": 12,
      "l1": 13, "l2": 14, "l3": 15, "l4": 16, "l5": 17, "s1": 18, "sacrum": 18, "pelvis": 19, "iliac": 19, "ilium": 19}
def parse_construct(txt: str) -> dict:
    s = str(txt).lower().replace("–", "-").replace("—", "-")
    levels = [LV[m] for m in re.findall(r"\b(t1[0-2]|t[1-9]|l[1-5]|s1|sacrum|pelvis|iliac|ilium)\b", s) if m in LV]
    uiv = min(levels) if levels else np.nan; liv = max(levels) if levels else np.nan
    out = {"uiv_level": uiv, "liv_level": liv, "construct_total_levels": (liv - uiv) if levels else np.nan,
           "uiv_thoracic": float(uiv <= 12) if levels else np.nan, "liv_pelvis": float(liv >= 18) if levels else np.nan,
           "crosses_tl_junction": float(uiv <= 12 and liv >= 13) if levels else np.nan,
           "has_tlif": float(bool(re.search(r"\btlif\b", s))), "has_alif": float(bool(re.search(r"\balif\b", s))),
           "has_psf_text": float(bool(re.search(r"posterior|psf|pedicle|rod|instrumentation", s))),
           "n_llif_levels_text": float(len(re.findall(r"\b(?:x|l)lif\b", s)))}
    return out
cf = pd.DataFrame([parse_construct(a + " " + b) for a, b in zip(df["Case/Type of Surgery"].astype(str), df["Additional Procedures w/in surgery"].astype(str))])
print("construct features parsed; UIV thoracic:", int(np.nansum(cf["uiv_thoracic"])), "pelvis:", int(np.nansum(cf["liv_pelvis"])),
      "crosses TLJ:", int(np.nansum(cf["crosses_tl_junction"])), "median total levels:", np.nanmedian(cf["construct_total_levels"]))
CF = ["uiv_level", "liv_level", "construct_total_levels", "uiv_thoracic", "liv_pelvis", "crosses_tl_junction", "has_tlif", "has_alif", "n_llif_levels_text"]
for c in CF: df[c] = cf[c].values
pv.IMPUTABLE = pv.IMPUTABLE + ["uiv_level", "liv_level", "construct_total_levels"]
pv.NUMERIC = pv.NUMERIC + ["uiv_level", "liv_level", "construct_total_levels", "n_llif_levels_text"]

X_full = pv.encode(df, pv.FULL_FEATURES)
X_ext = pv.encode(df, pv.FULL_FEATURES + pv.EXT_FEATURES)
X_cf = pv.encode(df, pv.FULL_FEATURES + pv.EXT_FEATURES + CF)
X_cf_notext = pv.encode(df, [c for c in pv.FULL_FEATURES if c not in ("Case/Type of Surgery", "Additional Procedures w/in surgery")] + pv.EXT_FEATURES + CF)
cv_rsf(X_full, "baseline v2 (PCA3)")
cv_rsf(X_ext, "+ extended perioperative vars (PCA3)")
cv_rsf(X_cf, "+ extended + parsed construct features (PCA3)")
cv_rsf(X_cf_notext, "+ extended + construct, free-text dummies removed (PCA3)")
cv_rsf(X_cf_notext, "+ extended + construct, no text, raw continuous (no PCA)", prep_kw={"n_pca": 0})

# ---------------------------------------------------------------- 2. discrete-time person-period XGBoost
import xgboost as xgb
def person_period(Xm, tt, ee, width=3.0, tmax=60.0):
    rows, ys, ids = [], [], []
    edges = np.arange(0, tmax + width, width)
    for i in range(len(tt)):
        for k in range(len(edges) - 1):
            a, b = edges[k], edges[k + 1]
            if tt[i] <= a: break
            rows.append(np.concatenate([Xm[i], [k]])); ys.append(int(ee[i] == 1 and a < tt[i] <= b)); ids.append(i)
            if tt[i] <= b: break
    return np.array(rows), np.array(ys), np.array(ids), edges
def cv_discrete(X, label, prep_kw=None):
    oof = np.full(len(df), np.nan)
    for tr, te in FOLDS:
        pp = pv.Preprocessor(**(prep_kw or {})).fit(X.iloc[tr]); Xtr, Xte = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te])
        R, y, ids, edges = person_period(Xtr, t[tr], e[tr])
        m = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
                              random_state=SEED, n_jobs=4, verbosity=0).fit(R, y)
        K = len(edges) - 1; S = np.ones(len(te))
        for k in range(K):
            h = m.predict_proba(np.concatenate([Xte, np.full((len(te), 1), k)], axis=1))[:, 1]; S *= (1 - h)
            if edges[k + 1] >= 36: break   # risk score = 1 - S(36 mo)
        oof[te] = 1 - S
    c = pooled(oof); res[label] = c; print(f"{label:70s} C={c:.3f}", flush=True)
cv_discrete(X_full, "discrete-time XGBoost (3-mo intervals), v2 features")
cv_discrete(X_cf_notext, "discrete-time XGBoost, extended+construct, no text, raw", prep_kw={"n_pca": 0})

# ---------------------------------------------------------------- 3. within-fold synthetic augmentation (SMOTE-style)
def smote_aug(Xtr, ttr, etr, n_new=None, k=5, rng=np.random.default_rng(SEED)):
    from sklearn.neighbors import NearestNeighbors
    n_new = n_new or len(Xtr)
    out_X, out_t, out_e = [Xtr], [ttr], [etr]
    for cls in (0, 1):
        idx = np.where(etr == cls)[0]
        nn = NearestNeighbors(n_neighbors=k + 1).fit(Xtr[idx])
        pick = rng.choice(idx, size=int(n_new * (len(idx) / len(Xtr))), replace=True)
        nbrs = nn.kneighbors(Xtr[pick], return_distance=False)[:, 1:]
        j = idx[nbrs[np.arange(len(pick)), rng.integers(0, k, len(pick))]]
        lam = rng.uniform(0, 1, (len(pick), 1))
        out_X.append(Xtr[pick] + lam * (Xtr[j] - Xtr[pick])); out_t.append(ttr[pick] + lam[:, 0] * (ttr[j] - ttr[pick])); out_e.append(np.full(len(pick), cls))
    return np.vstack(out_X), np.concatenate(out_t), np.concatenate(out_e)
cv_rsf(X_full, "RSF + within-fold SMOTE-style augmentation (x2 training rows)", aug=smote_aug)
cv_rsf(X_full, "RSF + within-fold augmentation, events only oversampled x3",
       aug=lambda X_, t_, e_: smote_aug(X_, t_, e_, n_new=int(2 * (e_ == 1).sum() / max(1e-9, (e_ == 1).mean()))))

# ---------------------------------------------------------------- 4. inner feature selection (permutation importance on an inner split)
def perm_select(Xtr, ttr, etr, keep_frac=0.5):
    from sklearn.model_selection import train_test_split
    a, b = train_test_split(np.arange(len(Xtr)), test_size=0.3, random_state=SEED, stratify=etr)
    m = rsf_factory().fit(Xtr[a], ttr[a], etr[a]); base = concordance_index_censored(etr[b].astype(bool), ttr[b], m.predict_risk(Xtr[b]))[0]
    rng = np.random.default_rng(SEED); imp = np.zeros(Xtr.shape[1])
    for j in range(Xtr.shape[1]):
        Xp = Xtr[b].copy(); Xp[:, j] = rng.permutation(Xp[:, j]); imp[j] = base - concordance_index_censored(etr[b].astype(bool), ttr[b], m.predict_risk(Xp))[0]
    k = max(5, int(keep_frac * Xtr.shape[1])); return np.argsort(-imp)[:k]
cv_rsf(X_full, "RSF + inner permutation-importance selection (top 50% features)", select=perm_select)
cv_rsf(X_cf_notext, "RSF + selection, extended+construct, no text, raw", prep_kw={"n_pca": 0}, select=perm_select)

json.dump(res, open(pv.EXP / "explore_more_signal.json", "w"), indent=2)
print("saved ->", pv.EXP / "explore_more_signal.json")
