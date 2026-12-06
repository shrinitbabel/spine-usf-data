"""
Reviewer-response sensitivity analyses (Neurosurgery Practice reviewers, Nov 2026).

Same honest 10-fold RSF pipeline as honest_cv.py / sensitivity_no_preasd.py, run on:
  A. Primary cohort, full feature set            -> pooled OOF C-index + time-dependent AUC
                                                    with 1000-sample bootstrap 95% CIs (R1 #5)
  B. Primary cohort, PRE/INTRA-operative features -> drops post-op alignment, index complications,
     only (no post-op alignment / complications / LOS)  length of stay (R1 #1: preop prediction?)
  C. 6-month landmark cohort                     -> patients event-free and still followed at 6 mo;
                                                    removes early radiographic change (R2 2a/2b)
  D. Short constructs (1-2 lateral levels),      -> construct-heterogeneity check (R2 2c)
     no pelvic fixation
  E. Follow-up >= 12 mo or event                 -> replicates the existing sweep for completeness

Outputs: experiments/sensitivity_reviewer_response.json
"""
from __future__ import annotations
import json, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
HORIZONS = np.array([12.0, 24.0, 36.0, 48.0, 60.0])
N_BOOT = 1000
RNG = np.random.default_rng(42)

FULL_FEATURES = [
    "Sex", "Age", "BMI", "prior back surgeries? (y=1)",
    "dx_adjacent_segment", "dx_spondylolisthesis", "dx_spondylosis",
    "dx_stenosis", "dx_scoliosis", "dx_flat_back", "dx_sagittal_imbalance",
    "dx_post_laminectomy", "dx_deformity",
    "Case/Type of Surgery", "Additional Procedures w/in surgery",
    "levels_fused_count",
    "Perc screws?", "Open", "Open Check V2", "Standalone XLIF Check",
    "Retroperitoneal Approach (LLIF ± ALIF)", "Anterior + Posterior Apporoach",
    "Osteotomies (yes/no)", "osteotomy level",
    "ALIF Count", "Lateral Count", "ACR (y=1)", "ACR level",
    "Average PI", "PI-LL angle mismatch", "ABS PI-LL angle mismatch",
    "PI-LL Mismatch Category (1 = mismatch > +/- 9",
    "PI-LL Mismatch Category (1 = mismatch > +/- 10",
    "(1 = PI>50)",
    "Post-op SS", "post PI", "post PT", "post LL", "post SVA",
    "infection 1=yes", "DVT  1=yes", "PE  1=yes", "MI 1=yes",
    "femoral palsy (knee extension weakness) 1=yes",
    "hip flexion weakness (iliopsoas weakness)  1=yes",
    "acute thigh paresthesia (immediate post op)", "psoas hematoma",
    "length of hospital stay (d)",
]
POSTOP_ONLY = [
    "Post-op SS", "post PI", "post PT", "post LL", "post SVA",
    "infection 1=yes", "DVT  1=yes", "PE  1=yes", "MI 1=yes",
    "femoral palsy (knee extension weakness) 1=yes",
    "hip flexion weakness (iliopsoas weakness)  1=yes",
    "acute thigh paresthesia (immediate post op)", "psoas hematoma",
    "length of hospital stay (d)",
]
PREOP_FEATURES = [c for c in FULL_FEATURES if c not in POSTOP_ONLY]
NUMERIC = [
    "BMI", "ALIF Count", "Lateral Count",
    "Average PI", "PI-LL angle mismatch", "ABS PI-LL angle mismatch",
    "Post-op SS", "post PI", "post PT", "post LL", "post SVA",
    "length of hospital stay (d)", "levels_fused_count",
]


def load():
    df = pd.read_csv(ROOT / "cleaned_data.csv")
    df.columns = df.columns.str.strip().str.replace("\n", " ", regex=False)
    df["REVERIFIED ASD"] = df["REVERIFIED ASD"].fillna(0).astype(int)
    df["time_surv"] = np.where(df["REVERIFIED ASD"] == 1,
                               df["Time Until ASD Diagnosis (months)"], df["Time Without_ASD (months)"])
    df = df.dropna(subset=["time_surv"]).reset_index(drop=True)
    df["time_surv"] = df["time_surv"].astype(float)
    txt = (df["Case/Type of Surgery"].astype(str).str.lower() + " "
           + df["Additional Procedures w/in surgery"].astype(str).str.lower())
    df["pelvic_fixation"] = txt.str.contains(r"pelvi|iliac|s2ai|s2-ai|sacrum").astype(int)
    return df


def encode(df, feats):
    present = [c for c in feats if c in df.columns]
    X = df[present].copy()
    for c in NUMERIC:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    cats = X.select_dtypes(include=["object"]).columns.tolist()
    return pd.get_dummies(X, columns=cats, drop_first=True).fillna(0.0)


def fit_pipeline(X_tr):
    binary = [c for c in X_tr.columns if set(np.unique(X_tr[c])) <= {0, 1}]
    rare = [c for c in binary if X_tr[c].sum() < 5]
    keep = [c for c in X_tr.columns if c not in rare]
    num = [c for c in NUMERIC if c in keep]
    scaler = StandardScaler().fit(X_tr[num].values)
    pca = PCA(n_components=min(3, len(num)), random_state=42).fit(scaler.transform(X_tr[num].values))

    def tf(X):
        Xk = X[keep].copy()
        pcs = pca.transform(scaler.transform(Xk[num].values))
        return np.concatenate([Xk.drop(columns=num).astype(float).values, pcs], axis=1)
    return tf


def rsf():
    return RandomSurvivalForest(n_estimators=200, min_samples_split=4, min_samples_leaf=12,
                                max_features="sqrt", n_jobs=-1, random_state=42)


def run(label, df, feats, bootstrap=False):
    t0 = time.time()
    X = encode(df, feats)
    times = df["time_surv"].values
    events = df["REVERIFIED ASD"].astype(bool).values
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    oof = np.full(len(df), np.nan)
    cis, ibss = [], []
    auc_h = {h: [] for h in HORIZONS}
    grid = np.percentile(times, np.linspace(10, 90, 9))
    for tr, te in skf.split(X.values, events.astype(int)):
        if events[te].sum() == 0:
            continue
        tf = fit_pipeline(X.iloc[tr])
        Xtr, Xte = tf(X.iloc[tr]), tf(X.iloc[te])
        ytr = Surv.from_arrays(events[tr], times[tr])
        yte = Surv.from_arrays(events[te], times[te])
        m = rsf().fit(Xtr, ytr)
        risk = m.predict(Xte)
        oof[te] = risk
        cis.append(concordance_index_censored(events[te], times[te], risk)[0])
        S = np.array([np.interp(grid, fn.x, fn.y, left=1.0, right=fn.y[-1])
                      for fn in m.predict_survival_function(Xte, return_array=False)])
        try:
            ibss.append(integrated_brier_score(ytr, yte, S, times=grid))
        except Exception:
            ibss.append(np.nan)
        ev_t = times[te][events[te]]
        valid = HORIZONS[(HORIZONS > ev_t.min()) & (HORIZONS < ev_t.max())]
        try:
            a, _ = cumulative_dynamic_auc(ytr, yte, risk, valid)
            for h, v in zip(valid, a):
                auc_h[h].append(float(v))
        except Exception:
            pass
    pooled_c = concordance_index_censored(events, times, oof)[0]
    y_all = Surv.from_arrays(events, times)
    ev_t = times[events]
    valid_all = HORIZONS[(HORIZONS > ev_t.min()) & (HORIZONS < ev_t.max())]
    pooled_auc, _ = cumulative_dynamic_auc(y_all, y_all, oof, valid_all)
    out = {
        "label": label, "n": int(len(df)), "n_events": int(events.sum()),
        "n_features_encoded": int(X.shape[1]),
        "fold_cindex_mean": float(np.nanmean(cis)), "fold_cindex_sd": float(np.nanstd(cis, ddof=1)),
        "fold_ibs_mean": float(np.nanmean(ibss)), "fold_ibs_sd": float(np.nanstd(ibss, ddof=1)),
        "fold_auc": {int(h): {"mean": float(np.nanmean(auc_h[h])) if auc_h[h] else None,
                             "sd": float(np.nanstd(auc_h[h], ddof=1)) if len(auc_h[h]) > 1 else None,
                             "n_folds": len(auc_h[h])} for h in HORIZONS},
        "pooled_oof_cindex": float(pooled_c),
        "pooled_oof_auc": {int(h): float(v) for h, v in zip(valid_all, pooled_auc)},
        "at_risk": {int(h): int((times >= h).sum()) for h in HORIZONS},
    }
    if bootstrap:
        bc = []
        ba = {int(h): [] for h in valid_all}
        n = len(df)
        for _ in range(N_BOOT):
            idx = RNG.integers(0, n, n)
            e, t, r = events[idx], times[idx], oof[idx]
            if e.sum() < 5:
                continue
            bc.append(concordance_index_censored(e, t, r)[0])
            try:
                yb = Surv.from_arrays(e, t)
                a, _ = cumulative_dynamic_auc(y_all, yb, r, valid_all)
                for h, v in zip(valid_all, a):
                    ba[int(h)].append(float(v))
            except Exception:
                pass
        out["bootstrap_cindex_95ci"] = [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]
        out["bootstrap_auc_95ci"] = {h: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                     for h, v in ba.items() if v}
        out["n_boot"] = len(bc)
    out["seconds"] = round(time.time() - t0, 1)
    msg = (f"[{label}] n={out['n']} ev={out['n_events']} foldC={out['fold_cindex_mean']:.3f}+/-{out['fold_cindex_sd']:.3f} "
           f"pooledC={pooled_c:.3f} ")
    if bootstrap:
        msg += f"CI={out['bootstrap_cindex_95ci']} "
    msg += "AUC " + " ".join(f"{h}:{v:.3f}" for h, v in out["pooled_oof_auc"].items()) + f"  ({out['seconds']}s)"
    print(msg, flush=True)
    return out


if __name__ == "__main__":
    df = load()
    lv = pd.to_numeric(df["number of lateral levels?"], errors="coerce")
    results = [
        run("A_primary_full_features", df, FULL_FEATURES, bootstrap=True),
        run("B_preop_intraop_features_only", df, PREOP_FEATURES, bootstrap=True),
        run("C_landmark_6mo_event_free", df[df["time_surv"] > 6].reset_index(drop=True), FULL_FEATURES, bootstrap=True),
        run("D_short_constructs_1to2_levels_no_pelvic",
            df[(lv <= 2) & (df["pelvic_fixation"] == 0)].reset_index(drop=True), FULL_FEATURES, bootstrap=True),
        run("E_followup_ge12mo_or_event",
            df[(df["time_surv"] >= 12) | (df["REVERIFIED ASD"] == 1)].reset_index(drop=True), FULL_FEATURES, bootstrap=True),
    ]
    results.append({"preop_feature_list": PREOP_FEATURES, "dropped_postop_features": POSTOP_ONLY,
                    "n_pelvic_fixation": int(df["pelvic_fixation"].sum())})
    with open(EXP / "sensitivity_reviewer_response.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved ->", EXP / "sensitivity_reviewer_response.json")
