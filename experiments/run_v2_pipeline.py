"""
run_v2_pipeline — regenerate every modeling result for the revised (v2) analysis.

Cohort/preprocessing: experiments/pipeline_v2.py   (538 patients, median imputation + missing
indicators inside each fold, no post-op SVA).  Learners: experiments/models_v2.py (15 learners).

Writes, in the SAME formats the existing figure scripts consume:
  experiments/fold_metrics.csv                 fold x {RSF,DeepSurv,Ensemble}_{cindex,ibs,auc_12..60}
  experiments/calibration_bins_{RSF,DeepSurv,Ensemble}.csv   bin,n,pred_mean,obs,horizon
  experiments/calibration_results.json         oof_cindex / stability / ece / classification_36mo
  experiments/extended_results.json            oof_cindex (all learners) / spearman_corr / ensembles /
                                               rsf_time_auc / horizon_36mo_classification
  models/rsf_bundle.pkl, models/deepsurv_bundle.pkl   (same keys as fix_levels_and_retrain.py)
  experiments/shap_values_cohort.npz           shap_values, X_vals, feature_columns, base_value, bg_indices
plus new v2-specific files:
  experiments/v2_benchmark.json                pooled OOF C / AUC with bootstrap 95% CIs for every learner
  experiments/v2_sensitivity.json              RSF sensitivity analyses with bootstrap CIs
  experiments/cohort_flow_v2.json              exclusion flow
  cleaned_data.csv is REPLACED by the 538-row analytic cohort (registry kept in cleaned_data_registry_546.csv)
  so that the figure scripts, which align cached arrays to CSV rows, stay consistent.
Run:  python experiments/run_v2_pipeline.py [--skip-shap]
"""
from __future__ import annotations
import json, pickle, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sksurv.metrics import concordance_index_censored, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv
from lifelines import KaplanMeierFitter

sys.path.insert(0, str(Path(__file__).parent))
from pipeline_v2 import (ROOT, EXP, EVENT_COL, SEED, HORIZONS, FULL_FEATURES, PREOP_FEATURES,
                         load_registry, apply_exclusions, encode, Preprocessor)
from models_v2 import MODEL_FACTORIES, rsf_factory
warnings.filterwarnings("ignore")
RNG = np.random.default_rng(SEED)
N_BOOT = 1000
LEARNERS = list(MODEL_FACTORIES.keys())
ORIGINAL5 = ["RSF", "GBSA", "Coxnet", "CWGB", "DeepSurv"]       # ensemble keys used by generate_paper_figures


# ----------------------------------------------------------------------------- helpers
def pooled_auc(times, events, risk, horizons=HORIZONS):
    y = Surv.from_arrays(events.astype(bool), times)
    ev_t = times[events.astype(bool)]
    valid = horizons[(horizons > ev_t.min()) & (horizons < ev_t.max())]
    a, _ = cumulative_dynamic_auc(y, y, risk, valid)
    return {int(h): float(v) for h, v in zip(valid, a)}


def bootstrap_ci(times, events, risk, horizons=HORIZONS, n_boot=N_BOOT):
    n = len(times); y_all = Surv.from_arrays(events.astype(bool), times)
    ev_t = times[events.astype(bool)]
    valid = horizons[(horizons > ev_t.min()) & (horizons < ev_t.max())]
    bc, ba = [], {int(h): [] for h in valid}
    for _ in range(n_boot):
        idx = RNG.integers(0, n, n)
        e, t, r = events[idx].astype(bool), times[idx], risk[idx]
        if e.sum() < 5:
            continue
        bc.append(concordance_index_censored(e, t, r)[0])
        try:
            a, _ = cumulative_dynamic_auc(y_all, Surv.from_arrays(e, t), r, valid)
            for h, v in zip(valid, a):
                ba[int(h)].append(float(v))
        except Exception:
            pass
    return ([float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
            {h: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for h, v in ba.items() if v})


def ece_bins(times, events, S_h, h, model, q=10):
    """ECE at horizon h from pooled OOF survival predictions (same recipe as calibration_ensemble.py)."""
    ok = ~np.isnan(S_h)
    if ok.sum() < 20:
        return np.nan, []
    s, t, e = S_h[ok], times[ok], events[ok]
    bins = pd.qcut(pd.Series(s).rank(method="first"), q=q, labels=False, duplicates="drop").values
    ece, rows = 0.0, []
    for b in np.unique(bins):
        m = bins == b
        if m.sum() < 3:
            continue
        km = KaplanMeierFitter().fit(t[m], event_observed=e[m])
        obs = float(km.predict(h)); pm = float(s[m].mean())
        ece += m.sum() / len(s) * abs(pm - obs)
        rows.append({"bin": int(b), "n": int(m.sum()), "pred_mean": pm, "obs": obs, "horizon": int(h)})
    return float(ece), rows


def classify36(times, events, risk, S36, model):
    label = (events.astype(bool)) & (times < 36)
    evaluable = (events.astype(bool)) | (times >= 36)
    r, l = risk[evaluable], label[evaluable]
    thr = np.quantile(r, 0.67); pred = r >= thr
    out = {"model": model, "auc36": float(roc_auc_score(l, r)), "prec_top33": float(precision_score(l, pred, zero_division=0)),
           "recall_top33": float(recall_score(l, pred, zero_division=0)), "f1_top33": float(f1_score(l, pred, zero_division=0))}
    p36 = 1 - S36[evaluable]
    out.update({"pevent36_min": float(np.nanmin(p36)), "pevent36_max": float(np.nanmax(p36)), "pevent36_spread": float(np.nanmax(p36) - np.nanmin(p36))})
    return out


def cv_all(df, feats, learners, label=""):
    """Honest 10-fold CV. Returns per-learner OOF risk, OOF survival at HORIZONS, per-fold metrics."""
    X = encode(df, feats); times = df["time_surv"].values; events = df[EVENT_COL].values.astype(int)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    n = len(df)
    oof_risk = {m: np.full(n, np.nan) for m in learners}
    oof_S = {m: np.full((n, len(HORIZONS)), np.nan) for m in learners}
    fold_rows = []
    for fold, (tr, te) in enumerate(skf.split(X.values, events), 1):
        if events[te].sum() == 0:
            continue
        pp = Preprocessor().fit(X.iloc[tr]); Xtr, Xte = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te])
        ytr = Surv.from_arrays(events[tr].astype(bool), times[tr]); yte = Surv.from_arrays(events[te].astype(bool), times[te])
        t_min = max(times[tr].min(), times[te].min()) + 1e-3; t_max = min(times[tr].max(), times[te].max()) - 1e-3
        ibs_grid = np.linspace(t_min, t_max, 10)
        ev_t = times[te][events[te].astype(bool)]
        valid_h = HORIZONS[(HORIZONS > t_min) & (HORIZONS < t_max) & (HORIZONS > ev_t.min()) & (HORIZONS < ev_t.max())]
        row = {"fold": fold}
        fold_S = {}
        for m in learners:
            t0 = time.time()
            try:
                mdl = MODEL_FACTORIES[m]()
                mdl.fit(Xtr, times[tr], events[tr])
                risk = mdl.predict_risk(Xte); oof_risk[m][te] = risk
                S_h = mdl.predict_survival(Xte, HORIZONS); oof_S[m][te] = S_h
                S_grid = mdl.predict_survival(Xte, ibs_grid); fold_S[m] = (risk, S_grid)
                row[f"{m}_cindex"] = concordance_index_censored(events[te].astype(bool), times[te], risk)[0]
                try: row[f"{m}_ibs"] = integrated_brier_score(ytr, yte, np.clip(S_grid, 0, 1), times=ibs_grid)
                except Exception: row[f"{m}_ibs"] = np.nan
                try:
                    a, _ = cumulative_dynamic_auc(ytr, yte, risk, valid_h)
                    for h, v in zip(valid_h, a): row[f"{m}_auc_{int(h)}"] = float(v)
                except Exception: pass
                print(f"  {label} fold {fold:2d} {m:18s} C={row[f'{m}_cindex']:.3f} ({time.time()-t0:.1f}s)", flush=True)
            except Exception as ex:
                print(f"  {label} fold {fold:2d} {m:18s} FAILED {type(ex).__name__}: {ex}", flush=True)
        # rank-average ensemble of RSF + DeepSurv (as in calibration_ensemble.py)
        if "RSF" in fold_S and "DeepSurv" in fold_S:
            r = (pd.Series(fold_S["RSF"][0]).rank().values + pd.Series(fold_S["DeepSurv"][0]).rank().values) / 2
            S_grid = (fold_S["RSF"][1] + fold_S["DeepSurv"][1]) / 2
            oof_risk.setdefault("Ensemble", np.full(n, np.nan))[te] = r
            oof_S.setdefault("Ensemble", np.full((n, len(HORIZONS)), np.nan))[te] = (oof_S["RSF"][te] + oof_S["DeepSurv"][te]) / 2
            row["Ensemble_cindex"] = concordance_index_censored(events[te].astype(bool), times[te], r)[0]
            try: row["Ensemble_ibs"] = integrated_brier_score(ytr, yte, np.clip(S_grid, 0, 1), times=ibs_grid)
            except Exception: row["Ensemble_ibs"] = np.nan
            try:
                a, _ = cumulative_dynamic_auc(ytr, yte, r, valid_h)
                for h, v in zip(valid_h, a): row[f"Ensemble_auc_{int(h)}"] = float(v)
            except Exception: pass
        fold_rows.append(row)
    return X, times, events, oof_risk, oof_S, pd.DataFrame(fold_rows)


# ----------------------------------------------------------------------------- main
def main(skip_shap=False):
    t_start = time.time()
    reg = load_registry()
    df, flow = apply_exclusions(reg)
    json.dump(flow, open(EXP / "cohort_flow_v2.json", "w"), indent=2)
    print("Cohort flow:", flow)
    # replace cleaned_data.csv with the analytic cohort (figure scripts align cached arrays to its rows)
    keep_cols = [c for c in reg.columns if c not in ("surgery_date", "age_num", "raw_asd", "pelvic_fixation", "time_surv")]
    df[keep_cols].to_csv(ROOT / "cleaned_data.csv", index=False)
    print(f"cleaned_data.csv rewritten with {len(df)} rows (registry preserved in cleaned_data_registry_546.csv)")

    # ---------------- 1. full benchmark, all learners
    print("\n=== 10-fold CV, all learners ===")
    X, times, events, oof_risk, oof_S, fm = cv_all(df, FULL_FEATURES, LEARNERS, "full")
    models_done = [m for m in LEARNERS if not np.isnan(oof_risk[m]).all()]

    # fold_metrics.csv (RSF / DeepSurv / Ensemble, v1 layout)
    cols = ["fold"] + [f"{m}_{k}" for m in ["RSF", "DeepSurv", "Ensemble"] for k in ["cindex", "ibs", "auc_12", "auc_24", "auc_36", "auc_48", "auc_60"]]
    for c in cols:
        if c not in fm.columns: fm[c] = np.nan
    fm[cols].to_csv(EXP / "fold_metrics.csv", index=False)
    fm.to_csv(EXP / "fold_metrics_all_learners_v2.csv", index=False)

    # pooled OOF metrics + bootstrap CIs for every learner
    bench = {}
    for m in models_done + ["Ensemble"]:
        r = oof_risk[m]; ok = ~np.isnan(r)
        c = concordance_index_censored(events[ok].astype(bool), times[ok], r[ok])[0]
        auc = pooled_auc(times[ok], events[ok], r[ok])
        c_ci, a_ci = bootstrap_ci(times[ok], events[ok], r[ok])
        fc = fm[f"{m}_cindex"].dropna() if f"{m}_cindex" in fm else pd.Series(dtype=float)
        bench[m] = {"pooled_oof_cindex": float(c), "cindex_95ci": c_ci, "pooled_oof_auc": auc, "auc_95ci": a_ci,
                    "fold_cindex_mean": float(fc.mean()) if len(fc) else None, "fold_cindex_sd": float(fc.std(ddof=1)) if len(fc) > 1 else None,
                    "fold_ibs_mean": float(fm[f"{m}_ibs"].mean()) if f"{m}_ibs" in fm else None,
                    "fold_ibs_sd": float(fm[f"{m}_ibs"].std(ddof=1)) if f"{m}_ibs" in fm else None,
                    "n_folds_ok": int(len(fc))}
        print(f"{m:18s} pooled C={c:.3f} CI={c_ci[0]:.3f}-{c_ci[1]:.3f}  AUC12={auc.get(12, np.nan):.3f}", flush=True)

    # ECE + calibration bins (RSF, DeepSurv, Ensemble)
    ece, cls36 = {}, []
    for m in ["RSF", "DeepSurv", "Ensemble"]:
        ece[m] = {}; rows = []
        for j, h in enumerate(HORIZONS):
            e_h, b = ece_bins(times, events, oof_S[m][:, j], h, m); ece[m][str(int(h))] = e_h; rows += b
        pd.DataFrame(rows).to_csv(EXP / f"calibration_bins_{m}.csv", index=False)
        ok = ~np.isnan(oof_risk[m]); cls36.append(classify36(times[ok], events[ok], oof_risk[m][ok], oof_S[m][ok, 2], m))
    stability = {}
    for m in ["RSF", "DeepSurv", "Ensemble"]:
        stability[m] = {}
        for k in ["cindex", "ibs", "auc_12", "auc_24", "auc_36", "auc_48", "auc_60"]:
            s = fm[f"{m}_{k}"].dropna()
            if len(s): stability[m][f"{m}_{k}"] = {"mean": float(s.mean()), "std": float(s.std(ddof=0)), "min": float(s.min()), "max": float(s.max()), "range": float(s.max() - s.min())}
    json.dump({"oof_cindex": {m: bench[m]["pooled_oof_cindex"] for m in ["RSF", "DeepSurv", "Ensemble"]},
               "stability": stability, "ece": ece, "classification_36mo": cls36},
              open(EXP / "calibration_results.json", "w"), indent=2)

    # extended_results.json
    oof5 = {m: bench[m]["pooled_oof_cindex"] for m in ORIGINAL5 if m in bench}
    oof_all = {m: bench[m]["pooled_oof_cindex"] for m in models_done}
    ranks = pd.DataFrame({m: pd.Series(oof_risk[m]).rank() for m in models_done})
    corr = ranks.corr().to_dict()
    from itertools import combinations
    ens = {}
    for k in (2, 3):
        for combo in combinations(ORIGINAL5, k):
            r = np.mean([ranks[m].values for m in combo], axis=0); ok = ~np.isnan(r)
            ens["+".join(combo)] = float(concordance_index_censored(events[ok].astype(bool), times[ok], r[ok])[0])
    r = np.mean([ranks[m].values for m in ORIGINAL5], axis=0); ok = ~np.isnan(r)
    ens["+".join(ORIGINAL5)] = float(concordance_index_censored(events[ok].astype(bool), times[ok], r[ok])[0])
    rsf_time_auc = []
    for h in [12, 24, 36, 48, 60, 72]:
        col = f"RSF_auc_{h}"
        s = fm[col].dropna() if col in fm else pd.Series(dtype=float)
        rsf_time_auc.append({"horizon_months": h, "auc_mean": float(s.mean()) if len(s) else float("nan"),
                             "auc_std": float(s.std(ddof=0)) if len(s) else float("nan"), "n_folds": int(len(s))})
    cls36_ext = []
    for m in models_done:
        ok = ~np.isnan(oof_risk[m]); d = classify36(times[ok], events[ok], oof_risk[m][ok], oof_S[m][ok, 2], m)
        cls36_ext.append({k: d[k] for k in ["model", "auc36", "prec_top33", "recall_top33", "f1_top33"]})
    json.dump({"oof_cindex": oof_all, "oof_cindex_original5": oof5, "spearman_corr": corr, "ensembles": ens,
               "rsf_time_auc": rsf_time_auc, "horizon_36mo_classification": cls36_ext},
              open(EXP / "extended_results.json", "w"), indent=2)

    # ---------------- 2. RSF sensitivity analyses (bootstrap CIs)
    print("\n=== RSF sensitivity analyses ===")
    lv = pd.to_numeric(df["number of lateral levels?"], errors="coerce")
    pre = df["ASD B4 Surgery"].fillna(0).astype(int) == 1
    sens_defs = [
        ("A_primary_full_features", df, FULL_FEATURES),
        ("B_preop_intraop_features_only", df, PREOP_FEATURES),
        ("C_landmark_6mo_event_free", df[df["time_surv"] > 6].reset_index(drop=True), FULL_FEATURES),
        ("D_short_constructs_1to2_levels_no_pelvic", df[(lv <= 2) & (df["pelvic_fixation"] == 0)].reset_index(drop=True), FULL_FEATURES),
        ("E_followup_ge12mo_or_event", df[(df["time_surv"] >= 12) | (df[EVENT_COL] == 1)].reset_index(drop=True), FULL_FEATURES),
        ("F_no_preexisting_adjacent_degeneration", df[~pre].reset_index(drop=True), FULL_FEATURES),
    ]
    sens = {}
    for label, d_, feats in sens_defs:
        _, t_, e_, orisk, oS, fm_ = cv_all(d_, feats, ["RSF"], label)
        r = orisk["RSF"]; ok = ~np.isnan(r)
        c = concordance_index_censored(e_[ok].astype(bool), t_[ok], r[ok])[0]
        c_ci, a_ci = bootstrap_ci(t_[ok], e_[ok], r[ok])
        sens[label] = {"n": int(len(d_)), "n_events": int(e_.sum()), "pooled_oof_cindex": float(c), "cindex_95ci": c_ci,
                       "pooled_oof_auc": pooled_auc(t_[ok], e_[ok], r[ok]), "auc_95ci": a_ci,
                       "fold_cindex_mean": float(fm_["RSF_cindex"].mean()), "fold_cindex_sd": float(fm_["RSF_cindex"].std(ddof=1)),
                       "at_risk": {int(h): int((t_ >= h).sum()) for h in HORIZONS}}
        print(f"{label:42s} n={len(d_)} ev={int(e_.sum())} C={c:.3f} CI={c_ci[0]:.3f}-{c_ci[1]:.3f}", flush=True)
    json.dump(sens, open(EXP / "v2_sensitivity.json", "w"), indent=2)

    # ---------------- 3. final models on the full cohort -> bundles
    print("\n=== refit on full cohort, export bundles ===")
    pp = Preprocessor().fit(X); X_vals = pp.transform(X)
    rsf = rsf_factory().fit(X_vals, times, events)
    enc_cols = list(pp._impute(X).columns)
    bundle = {"model": rsf.est, "feature_columns": pp.feature_names, "encoded_columns": enc_cols,
              "rare_cols": [c for c in enc_cols if c not in pp.keep], "numeric_present": pp.num_keep,
              "scaler": pp.scaler, "pca": pp.pca, "X_vals": X_vals.astype(float),
              "imputation_medians": pp.medians.to_dict(), "missing_indicator_cols": pp.ind_cols,
              "times": times.astype(float), "events": events.astype(int), "pipeline_version": "v2_2026-11"}
    pickle.dump(bundle, open(ROOT / "models" / "rsf_bundle.pkl", "wb"))
    ds = MODEL_FACTORIES["DeepSurv"]().fit(X_vals, times, events)
    net = ds.model.net
    ds_bundle = {"state_dict": net.state_dict(), "in_features": X_vals.shape[1], "num_nodes": list(ds.hidden), "dropout": ds.dropout,
                 "baseline_hazards": ds.model.baseline_hazards_, "baseline_cumulative_hazards": ds.model.baseline_cumulative_hazards_,
                 "feature_columns": pp.feature_names, "encoded_columns": enc_cols, "rare_cols": bundle["rare_cols"],
                 "numeric_present": pp.num_keep, "scaler": pp.scaler, "pca": pp.pca,
                 "cohort_risk": ds.predict_risk(X_vals).astype(float), "pipeline_version": "v2_2026-11"}
    pickle.dump(ds_bundle, open(ROOT / "models" / "deepsurv_bundle.pkl", "wb"))
    pp.loadings().to_csv(EXP / "pca_loadings_v2.csv")
    print("bundles written; features:", len(pp.feature_names), "| PCA loadings:\n", pp.loadings().round(2))

    json.dump({"cohort_flow": flow, "n_features_final": len(pp.feature_names), "feature_columns": pp.feature_names,
               "missing_indicator_cols": pp.ind_cols, "learners": models_done, "benchmark": bench,
               "seconds": round(time.time() - t_start, 1)}, open(EXP / "v2_benchmark.json", "w"), indent=2)

    # ---------------- 4. static SHAP cache (PermutationExplainer, 50 background rows, all patients)
    if not skip_shap:
        import shap
        print("\n=== static SHAP (PermutationExplainer) over the cohort ===", flush=True)
        bg = np.random.RandomState(SEED).choice(len(X_vals), 50, replace=False)
        explainer = shap.PermutationExplainer(rsf.est.predict, X_vals[bg])
        t0 = time.time()
        sv = explainer(X_vals, max_evals=2 * X_vals.shape[1] + 1)
        np.savez(EXP / "shap_values_cohort.npz", shap_values=sv.values, X_vals=X_vals, feature_columns=np.array(pp.feature_names, dtype=object),
                 base_value=float(np.atleast_1d(sv.base_values)[0]), bg_indices=bg)
        print(f"SHAP cache written ({time.time()-t0:.0f}s)")
    print(f"\nDONE in {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main(skip_shap="--skip-shap" in sys.argv)
