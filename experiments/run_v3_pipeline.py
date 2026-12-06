"""
run_v3_pipeline — FINAL analysis for resubmission.

Cohort   : original 546-patient registry (no exclusions); event = REVERIFIED ASD (missing -> 0).
Features : v1 feature set WITHOUT post-op SVA (recorded in 17 patients).
Missing  : multiple imputation by chained equations (IterativeImputer, BayesianRidge), m = 5 posterior draws,
           fit INSIDE each training fold. Each learner is fit on every completed training set; test-fold risk
           scores are rank-averaged and survival curves averaged across the 5 imputations (Rubin-style pooling
           of predictions). Then rare-column drop + standardisation + PCA(3) as in v1.
Validation: 10-fold stratified CV (seed 42), pooled out-of-fold metrics, 1,000-sample bootstrap 95% CIs.

Writes the same files the figure scripts consume (fold_metrics.csv, calibration_*.csv/json, extended_results.json,
models/*.pkl, shap_values_cohort.npz) plus v3_benchmark.json, v3_sensitivity.json, v3_oof_rsf.npz.
Run: python experiments/run_v3_pipeline.py [--skip-shap]
"""
from __future__ import annotations
import json, pickle, sys, time, warnings
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from pipeline_v2 import ROOT, EXP, SEED, HORIZONS, FULL_FEATURES, PREOP_FEATURES, encode, Preprocessor
from models_v2 import MODEL_FACTORIES, rsf_factory
from run_v2_pipeline import pooled_auc, bootstrap_ci, ece_bins, classify36
warnings.filterwarnings("ignore")
M_IMP = 5
LEARNERS = list(MODEL_FACTORIES.keys())
ORIGINAL5 = ["RSF", "GBSA", "Coxnet", "CWGB", "DeepSurv"]
EVENT = "REVERIFIED ASD"


def load_cohort_546():
    df = pv.load_registry()
    df[EVENT] = df[EVENT].fillna(0).astype(int)
    df["time_surv"] = np.where(df[EVENT] == 1, df["Time Until ASD Diagnosis (months)"], df["Time Without_ASD (months)"])
    df = df.dropna(subset=["time_surv"]).reset_index(drop=True)
    df["time_surv"] = df["time_surv"].astype(float)
    return df


class MICE:
    """Fit on the training fold; draw m completed versions of train and test."""
    def __init__(self, X, m=M_IMP):
        text = [c for c in X.columns if c.startswith(("Case/Type of Surgery_", "Additional Procedures w/in surgery_"))]
        self.cols = [c for c in X.columns if c not in text]; self.m = m
    def complete(self, Xtr, Xte):
        out = []
        for k in range(self.m):
            imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, sample_posterior=True, random_state=SEED + k, skip_complete=True)
            imp.fit(Xtr[self.cols]); A, B = Xtr.copy(), Xte.copy()
            A[self.cols] = imp.transform(Xtr[self.cols]); B[self.cols] = imp.transform(Xte[self.cols])
            out.append((A, B))
        return out


def cv_all(df, feats, learners, label=""):
    X = encode(df, feats); times = df["time_surv"].values; events = df[EVENT].values.astype(int); n = len(df)
    mice = MICE(X)
    oof_risk = {m: np.full(n, np.nan) for m in learners}; oof_S = {m: np.full((n, len(HORIZONS)), np.nan) for m in learners}
    fold_rows = []
    for fold, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X.values, events), 1):
        ytr = Surv.from_arrays(events[tr].astype(bool), times[tr]); yte = Surv.from_arrays(events[te].astype(bool), times[te])
        t_min = max(times[tr].min(), times[te].min()) + 1e-3; t_max = min(times[tr].max(), times[te].max()) - 1e-3
        grid = np.linspace(t_min, t_max, 10); ev_t = times[te][events[te].astype(bool)]
        valid_h = HORIZONS[(HORIZONS > t_min) & (HORIZONS < t_max) & (HORIZONS > ev_t.min()) & (HORIZONS < ev_t.max())]
        completed = [(Preprocessor().fit(A), A, B) for A, B in mice.complete(X.iloc[tr], X.iloc[te])]
        mats = [(pp.transform(A), pp.transform(B)) for pp, A, B in completed]
        row = {"fold": fold}; fold_S = {}
        for m in learners:
            t0 = time.time()
            try:
                ranks, S_h, S_g = [], [], []
                for Xa, Xb in mats:
                    mdl = MODEL_FACTORIES[m]().fit(Xa, times[tr], events[tr])
                    ranks.append(pd.Series(mdl.predict_risk(Xb)).rank().values)
                    S_h.append(mdl.predict_survival(Xb, HORIZONS)); S_g.append(mdl.predict_survival(Xb, grid))
                risk = np.mean(ranks, 0); Sh = np.mean(S_h, 0); Sg = np.clip(np.mean(S_g, 0), 0, 1)
                oof_risk[m][te] = risk; oof_S[m][te] = Sh; fold_S[m] = (risk, Sg)
                row[f"{m}_cindex"] = concordance_index_censored(events[te].astype(bool), times[te], risk)[0]
                try: row[f"{m}_ibs"] = integrated_brier_score(ytr, yte, Sg, times=grid)
                except Exception: row[f"{m}_ibs"] = np.nan
                try:
                    a, _ = cumulative_dynamic_auc(ytr, yte, risk, valid_h)
                    for h, v in zip(valid_h, a): row[f"{m}_auc_{int(h)}"] = float(v)
                except Exception: pass
                print(f"  {label} fold {fold:2d} {m:18s} C={row[f'{m}_cindex']:.3f} ({time.time()-t0:.0f}s)", flush=True)
            except Exception as ex:
                print(f"  {label} fold {fold:2d} {m:18s} FAILED {type(ex).__name__}: {ex}", flush=True)
        if "RSF" in fold_S and "DeepSurv" in fold_S:
            r = (pd.Series(fold_S["RSF"][0]).rank().values + pd.Series(fold_S["DeepSurv"][0]).rank().values) / 2
            oof_risk.setdefault("Ensemble", np.full(n, np.nan))[te] = r
            oof_S.setdefault("Ensemble", np.full((n, len(HORIZONS)), np.nan))[te] = (oof_S["RSF"][te] + oof_S["DeepSurv"][te]) / 2
            row["Ensemble_cindex"] = concordance_index_censored(events[te].astype(bool), times[te], r)[0]
            try: row["Ensemble_ibs"] = integrated_brier_score(ytr, yte, (fold_S["RSF"][1] + fold_S["DeepSurv"][1]) / 2, times=grid)
            except Exception: row["Ensemble_ibs"] = np.nan
            try:
                a, _ = cumulative_dynamic_auc(ytr, yte, r, valid_h)
                for h, v in zip(valid_h, a): row[f"Ensemble_auc_{int(h)}"] = float(v)
            except Exception: pass
        fold_rows.append(row)
    return X, times, events, oof_risk, oof_S, pd.DataFrame(fold_rows)


def summarize(times, events, risk, fm=None, name=None):
    ok = ~np.isnan(risk)
    c = concordance_index_censored(events[ok].astype(bool), times[ok], risk[ok])[0]
    c_ci, a_ci = bootstrap_ci(times[ok], events[ok], risk[ok])
    out = {"pooled_oof_cindex": float(c), "cindex_95ci": c_ci, "pooled_oof_auc": pooled_auc(times[ok], events[ok], risk[ok]), "auc_95ci": a_ci}
    if fm is not None and f"{name}_cindex" in fm:
        fc = fm[f"{name}_cindex"].dropna()
        out.update({"fold_cindex_mean": float(fc.mean()), "fold_cindex_sd": float(fc.std(ddof=1)),
                    "fold_ibs_mean": float(fm[f"{name}_ibs"].mean()) if f"{name}_ibs" in fm else None,
                    "fold_ibs_sd": float(fm[f"{name}_ibs"].std(ddof=1)) if f"{name}_ibs" in fm else None})
    return out


def main(skip_shap=False):
    t_start = time.time()
    df = load_cohort_546(); print(f"cohort {len(df)}  events {int(df[EVENT].sum())}", flush=True)
    json.dump({"registry": len(df), "excluded": 0, "analytic_cohort": len(df), "events": int(df[EVENT].sum())}, open(EXP / "cohort_flow_v3.json", "w"), indent=2)

    # ---------- 1. benchmark
    print("\n=== 10-fold CV x MICE(m=5), all learners ===", flush=True)
    X, times, events, oof_risk, oof_S, fm = cv_all(df, FULL_FEATURES, LEARNERS, "full")
    done = [m for m in LEARNERS if not np.isnan(oof_risk[m]).all()]
    cols = ["fold"] + [f"{m}_{k}" for m in ["RSF", "DeepSurv", "Ensemble"] for k in ["cindex", "ibs", "auc_12", "auc_24", "auc_36", "auc_48", "auc_60"]]
    for c in cols:
        if c not in fm.columns: fm[c] = np.nan
    fm[cols].to_csv(EXP / "fold_metrics.csv", index=False); fm.to_csv(EXP / "fold_metrics_all_learners_v3.csv", index=False)
    bench = {m: summarize(times, events, oof_risk[m], fm, m) for m in done + ["Ensemble"]}
    for m in done + ["Ensemble"]:
        b = bench[m]; print(f"{m:18s} C={b['pooled_oof_cindex']:.3f} ({b['cindex_95ci'][0]:.3f}-{b['cindex_95ci'][1]:.3f}) AUC12={b['pooled_oof_auc'].get(12, np.nan):.3f}", flush=True)
    np.savez(EXP / "v3_oof_rsf.npz", risk=oof_risk["RSF"], S=oof_S["RSF"], horizons=HORIZONS, times=times, events=events)

    ece, cls36, stability = {}, [], {}
    for m in ["RSF", "DeepSurv", "Ensemble"]:
        ece[m], rows = {}, []
        for j, h in enumerate(HORIZONS):
            e_h, b_ = ece_bins(times, events, oof_S[m][:, j], h, m); ece[m][str(int(h))] = e_h; rows += b_
        pd.DataFrame(rows).to_csv(EXP / f"calibration_bins_{m}.csv", index=False)
        ok = ~np.isnan(oof_risk[m]); cls36.append(classify36(times[ok], events[ok], oof_risk[m][ok], oof_S[m][ok, 2], m))
        stability[m] = {f"{m}_{k}": {"mean": float(s.mean()), "std": float(s.std(ddof=0)), "min": float(s.min()), "max": float(s.max()), "range": float(s.max() - s.min())}
                        for k in ["cindex", "ibs", "auc_12", "auc_24", "auc_36", "auc_48", "auc_60"] if len(s := fm[f"{m}_{k}"].dropna())}
    json.dump({"oof_cindex": {m: bench[m]["pooled_oof_cindex"] for m in ["RSF", "DeepSurv", "Ensemble"]}, "stability": stability, "ece": ece,
               "classification_36mo": cls36}, open(EXP / "calibration_results.json", "w"), indent=2)
    ranks = pd.DataFrame({m: pd.Series(oof_risk[m]).rank() for m in done})
    ens = {}
    for k in (2, 3):
        for combo in combinations(ORIGINAL5, k):
            r = np.mean([ranks[m].values for m in combo], 0); ens["+".join(combo)] = float(concordance_index_censored(events.astype(bool), times, r)[0])
    ens["+".join(ORIGINAL5)] = float(concordance_index_censored(events.astype(bool), times, np.mean([ranks[m].values for m in ORIGINAL5], 0))[0])
    rsf_time_auc = [{"horizon_months": h, "auc_mean": float(s.mean()) if len(s := fm[f"RSF_auc_{h}"].dropna() if f"RSF_auc_{h}" in fm else pd.Series(dtype=float)) else float("nan"),
                     "auc_std": float(s.std(ddof=0)) if len(s) else float("nan"), "n_folds": int(len(s))} for h in [12, 24, 36, 48, 60]]
    json.dump({"oof_cindex": {m: bench[m]["pooled_oof_cindex"] for m in done}, "spearman_corr": ranks.corr().to_dict(), "ensembles": ens,
               "rsf_time_auc": rsf_time_auc,
               "horizon_36mo_classification": [{k: d[k] for k in ["model", "auc36", "prec_top33", "recall_top33", "f1_top33"]}
                                               for d in (classify36(times, events, oof_risk[m], oof_S[m][:, 2], m) for m in done)]},
              open(EXP / "extended_results.json", "w"), indent=2)

    # ---------- 2. RSF sensitivity analyses
    print("\n=== RSF sensitivity analyses ===", flush=True)
    lv = pd.to_numeric(df["number of lateral levels?"], errors="coerce"); pre = df["ASD B4 Surgery"].fillna(0).astype(int) == 1
    sens = {}
    for label, d_, feats in [("A_primary_full_features", df, FULL_FEATURES), ("B_preop_intraop_features_only", df, PREOP_FEATURES),
                             ("C_landmark_6mo_event_free", df[df["time_surv"] > 6].reset_index(drop=True), FULL_FEATURES),
                             ("D_short_constructs_1to2_levels_no_pelvic", df[(lv <= 2) & (df["pelvic_fixation"] == 0)].reset_index(drop=True), FULL_FEATURES),
                             ("E_followup_ge12mo_or_event", df[(df["time_surv"] >= 12) | (df[EVENT] == 1)].reset_index(drop=True), FULL_FEATURES),
                             ("F_no_preexisting_adjacent_degeneration", df[~pre].reset_index(drop=True), FULL_FEATURES)]:
        if label == "A_primary_full_features":
            t_, e_, r_, fm_ = times, events, oof_risk["RSF"], fm
        else:
            _, t_, e_, orisk, _, fm_ = cv_all(d_, feats, ["RSF"], label); r_ = orisk["RSF"]
        s = summarize(t_, e_, r_, fm_, "RSF"); s.update({"n": int(len(d_)), "n_events": int(e_.sum()), "at_risk": {int(h): int((t_ >= h).sum()) for h in HORIZONS}})
        sens[label] = s; print(f"{label:42s} n={len(d_)} ev={int(e_.sum())} C={s['pooled_oof_cindex']:.3f} ({s['cindex_95ci'][0]:.3f}-{s['cindex_95ci'][1]:.3f})", flush=True)
    json.dump(sens, open(EXP / "v3_sensitivity.json", "w"), indent=2)

    # ---------- 3. final model (refit on full cohort, first completed dataset) -> bundles
    print("\n=== refit on full cohort ===", flush=True)
    imp = IterativeImputer(estimator=BayesianRidge(), max_iter=10, sample_posterior=False, random_state=SEED, skip_complete=True)
    mice = MICE(X); Xc = X.copy(); Xc[mice.cols] = imp.fit_transform(X[mice.cols])
    pp = Preprocessor().fit(Xc); X_vals = pp.transform(Xc)
    rsf = rsf_factory().fit(X_vals, times, events)
    enc_cols = list(Xc.columns)
    bundle = {"model": rsf.est, "feature_columns": pp.feature_names, "encoded_columns": enc_cols, "rare_cols": [c for c in enc_cols if c not in pp.keep],
              "numeric_present": pp.num_keep, "scaler": pp.scaler, "pca": pp.pca, "X_vals": X_vals.astype(float), "imputer": imp, "imputer_columns": mice.cols,
              "times": times.astype(float), "events": events.astype(int), "pipeline_version": "v3_mice_m5_546"}
    pickle.dump(bundle, open(ROOT / "models" / "rsf_bundle.pkl", "wb"))
    ds = MODEL_FACTORIES["DeepSurv"]().fit(X_vals, times, events)
    pickle.dump({"state_dict": ds.model.net.state_dict(), "in_features": X_vals.shape[1], "num_nodes": list(ds.hidden), "dropout": ds.dropout,
                 "baseline_hazards": ds.model.baseline_hazards_, "baseline_cumulative_hazards": ds.model.baseline_cumulative_hazards_,
                 "feature_columns": pp.feature_names, "encoded_columns": enc_cols, "rare_cols": bundle["rare_cols"], "numeric_present": pp.num_keep,
                 "scaler": pp.scaler, "pca": pp.pca, "cohort_risk": ds.predict_risk(X_vals).astype(float), "pipeline_version": "v3_mice_m5_546"},
                open(ROOT / "models" / "deepsurv_bundle.pkl", "wb"))
    pp.loadings().to_csv(EXP / "pca_loadings_v3.csv"); print(pp.loadings().round(2), flush=True)
    json.dump({"n": len(df), "n_events": int(events.sum()), "imputation": "MICE m=5 within folds", "n_features_final": len(pp.feature_names),
               "feature_columns": pp.feature_names, "learners": done, "benchmark": bench, "seconds": round(time.time() - t_start)},
              open(EXP / "v3_benchmark.json", "w"), indent=2)

    if not skip_shap:
        import shap
        print("\n=== static SHAP ===", flush=True)
        bg = np.random.RandomState(SEED).choice(len(X_vals), 50, replace=False)
        sv = shap.PermutationExplainer(rsf.est.predict, X_vals[bg])(X_vals, max_evals=2 * X_vals.shape[1] + 1)
        np.savez(EXP / "shap_values_cohort.npz", shap_values=sv.values, X_vals=X_vals, feature_columns=np.array(pp.feature_names, dtype=object),
                 base_value=float(np.atleast_1d(sv.base_values)[0]), bg_indices=bg)
    print(f"\nDONE in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main(skip_shap="--skip-shap" in sys.argv)
