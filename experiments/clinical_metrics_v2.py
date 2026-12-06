"""
Complementary (use-oriented) performance metrics for the RSF on honest 10-fold OOF predictions:
  * risk-group stratification: KM ASD-free survival by predicted-risk tertile, log-rank, Cox HR top vs bottom tertile
  * observed 12/24-month event rates per tertile
  * Brier score at 12/24/36 months vs the Kaplan-Meier null model and the Index of Prediction Accuracy (IPA = 1 - Brier/Brier_null)
  * calibration slope / intercept at 12 and 24 months (logistic recalibration of log-odds of predicted event probability, IPCW-free approximation on evaluable patients)
  * decision-curve net benefit at 12 and 24 months vs treat-all / treat-none (KM-based observed risk within predicted-risk strata)
Usage: python experiments/clinical_metrics_v2.py [oof_risk.npy]   (default: recompute RSF v2 OOF)
Outputs: experiments/clinical_metrics_v2.json, figures/fig38_risk_tertiles_km.png, figures/fig39_decision_curve.png
"""
from __future__ import annotations
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import brier_score, concordance_index_censored
from sksurv.util import Surv
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from models_v2 import rsf_factory
warnings.filterwarnings("ignore")
SEED = 42; EXP, FIG = pv.EXP, pv.ROOT / "figures"
HORIZONS = np.array([12., 24., 36.])

df, _ = pv.load_cohort(); t = df["time_surv"].values; e = df[pv.EVENT_COL].values.astype(int)
X = pv.encode(df)
oof_risk = np.full(len(df), np.nan); oof_S = np.full((len(df), len(HORIZONS)), np.nan)
for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(X.values, e):
    pp = pv.Preprocessor().fit(X.iloc[tr]); m = rsf_factory().fit(pp.transform(X.iloc[tr]), t[tr], e[tr])
    Xte = pp.transform(X.iloc[te]); oof_risk[te] = m.predict_risk(Xte); oof_S[te] = m.predict_survival(Xte, HORIZONS)
if len(sys.argv) > 1:  # external risk vector (e.g. nested-CV OOF) for the ranking-based metrics
    oof_risk = np.load(sys.argv[1]); print("using external OOF risk", sys.argv[1])
out = {"c_index": float(concordance_index_censored(e.astype(bool), t, oof_risk)[0])}

# ---- risk tertiles
ter = pd.qcut(pd.Series(oof_risk).rank(method="first"), 3, labels=["Low", "Intermediate", "High"]).astype(str).values
km = {}; fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
for g, col in zip(["Low", "Intermediate", "High"], ["#2b6cb0", "#b7791f", "#c53030"]):
    k = KaplanMeierFitter().fit(t[ter == g], e[ter == g], label=f"{g} predicted risk (n={int((ter == g).sum())})")
    k.plot_survival_function(ax=ax, ci_show=True, color=col)
    km[g] = {"n": int((ter == g).sum()), "events": int(e[ter == g].sum()), "asd_free_12": float(k.predict(12)), "asd_free_24": float(k.predict(24)),
             "asd_free_36": float(k.predict(36)), "event_rate_12": 1 - float(k.predict(12)), "event_rate_24": 1 - float(k.predict(24))}
lr = multivariate_logrank_test(t, ter, e); lr2 = logrank_test(t[ter == "High"], t[ter == "Low"], e[ter == "High"], e[ter == "Low"])
cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "high": (ter == "High").astype(int), "mid": (ter == "Intermediate").astype(int)}), "T", "E")
hr_high = float(np.exp(cph.params_["high"])); hr_ci = [float(x) for x in np.exp(cph.confidence_intervals_.loc["high"])]
hr_mid = float(np.exp(cph.params_["mid"]))
cph_c = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "z": (oof_risk - oof_risk.mean()) / oof_risk.std()}), "T", "E")
hr_sd = float(np.exp(cph_c.params_["z"])); hr_sd_ci = [float(x) for x in np.exp(cph_c.confidence_intervals_.loc["z"])]
out["tertiles"] = km; out["logrank_3group_p"] = float(lr.p_value); out["logrank_high_vs_low_p"] = float(lr2.p_value)
out["hr_high_vs_low"] = hr_high; out["hr_high_vs_low_95ci"] = hr_ci; out["hr_mid_vs_low"] = hr_mid
out["hr_per_sd_risk"] = hr_sd; out["hr_per_sd_95ci"] = hr_sd_ci
ax.set_xlim(0, 60); ax.set_xlabel("Months after index LLIF"); ax.set_ylabel("Radiographic ASD-free probability")
ax.set_title(f"Out-of-fold risk tertiles (log-rank p = {lr.p_value:.3f}; HR high vs low = {hr_high:.2f})", fontsize=10)
ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(FIG / "fig38_risk_tertiles_km.png"); plt.close(fig)

# ---- Brier / IPA vs KM null
y = Surv.from_arrays(e.astype(bool), t); kmn = KaplanMeierFitter().fit(t, e)
brier = {}
for j, h in enumerate(HORIZONS):
    _, bs = brier_score(y, y, np.clip(oof_S[:, j], 1e-6, 1 - 1e-6)[:, None], [h])
    _, bs0 = brier_score(y, y, np.full((len(t), 1), float(kmn.predict(h))), [h])
    brier[int(h)] = {"brier_model": float(bs[0]), "brier_null_km": float(bs0[0]), "IPA": float(1 - bs[0] / bs0[0])}
out["brier_ipa"] = brier

# ---- calibration slope (evaluable patients: event before h, or followed beyond h)
from sklearn.linear_model import LogisticRegression
cal = {}
for j, h in enumerate(HORIZONS[:2]):
    evaluable = (e.astype(bool) & (t <= h)) | (t > h); lab = (e.astype(bool) & (t <= h))[evaluable]
    p = np.clip(1 - oof_S[evaluable, j], 1e-4, 1 - 1e-4); lo = np.log(p / (1 - p))
    lr_ = LogisticRegression(C=1e6).fit(lo[:, None], lab.astype(int))
    cal[int(h)] = {"n_evaluable": int(evaluable.sum()), "slope": float(lr_.coef_[0][0]), "intercept": float(lr_.intercept_[0]),
                   "mean_pred": float(p.mean()), "observed": float(lab.mean())}
out["calibration"] = cal

# ---- decision curve (KM-based) at 12 and 24 months
def net_benefit(h, j, thresholds):
    p_ev = 1 - oof_S[:, j]; N = len(t); nb_model, nb_all = [], []
    for thr in thresholds:
        sel = p_ev >= thr
        if sel.sum() == 0: nb_model.append(0.0)
        else:
            k = KaplanMeierFitter().fit(t[sel], e[sel]); tp = (1 - float(k.predict(h))) * sel.sum() / N; fp = float(k.predict(h)) * sel.sum() / N
            nb_model.append(tp - fp * thr / (1 - thr))
        risk_all = 1 - float(kmn.predict(h)); nb_all.append(risk_all - (1 - risk_all) * thr / (1 - thr))
    return np.array(nb_model), np.array(nb_all)
thr = np.arange(0.05, 0.61, 0.01); dca = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
for ax, (j, h) in zip(axes, enumerate([12., 24.])):
    nbm, nba = net_benefit(h, j, thr)
    ax.plot(thr, nbm, lw=2, color="#2b6cb0", label="RSF (out-of-fold)"); ax.plot(thr, nba, lw=1.5, color="#888", ls="--", label="Intensify surveillance for all")
    ax.axhline(0, color="#333", lw=1, label="Surveillance for none"); ax.set_ylim(-0.05, max(0.25, nbm.max() + 0.03))
    ax.set_xlabel("Threshold probability of radiographic ASD"); ax.set_ylabel("Net benefit"); ax.set_title(f"{int(h)}-month horizon"); ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    better = thr[nbm > np.maximum(nba, 0) + 1e-9]
    dca[int(h)] = {"thresholds_where_model_beats_both": [float(better.min()), float(better.max())] if len(better) else None,
                   "nb_model_at_0.20": float(np.interp(0.20, thr, nbm)), "nb_all_at_0.20": float(np.interp(0.20, thr, nba)),
                   "nb_model_at_0.30": float(np.interp(0.30, thr, nbm)), "nb_all_at_0.30": float(np.interp(0.30, thr, nba))}
fig.suptitle("Decision curve analysis (KM-based net benefit of using the model to select patients for intensified imaging surveillance)", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig39_decision_curve.png"); plt.close(fig)
out["decision_curve"] = dca
json.dump(out, open(EXP / "clinical_metrics_v2.json", "w"), indent=2)
print(json.dumps(out, indent=1, default=float)[:4000])
