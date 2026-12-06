"""Clinical-utility metrics on the FINAL (v3: 546, MICE m=5) RSF out-of-fold predictions (experiments/v3_oof_rsf.npz):
risk tertiles (KM, log-rank, Cox HR), Brier/IPA vs KM null, calibration slope, decision curves at 12 and 24 months.
Outputs: experiments/clinical_metrics_v3.json, figures/fig38_risk_tertiles_km.png, figures/fig39_decision_curve.png"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sksurv.metrics import brier_score, concordance_index_censored
from sksurv.util import Surv
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

ROOT = Path(__file__).resolve().parent.parent; EXP, FIG = ROOT / "experiments", ROOT / "figures"
z = np.load(EXP / "v3_oof_rsf.npz"); risk, S, H, t, e = z["risk"], z["S"], z["horizons"], z["times"], z["events"].astype(int)
out = {"c_index": float(concordance_index_censored(e.astype(bool), t, risk)[0])}

ter = pd.qcut(pd.Series(risk).rank(method="first"), 3, labels=["Low", "Intermediate", "High"]).astype(str).values
fig, ax = plt.subplots(figsize=(7, 5), dpi=300); km = {}
for g, col in zip(["Low", "Intermediate", "High"], ["#2b6cb0", "#b7791f", "#c53030"]):
    k = KaplanMeierFitter().fit(t[ter == g], e[ter == g], label=f"{g} predicted risk (n={int((ter == g).sum())})"); k.plot_survival_function(ax=ax, color=col)
    km[g] = {"n": int((ter == g).sum()), "events": int(e[ter == g].sum()), **{f"asd_free_{h}": float(k.predict(h)) for h in (12, 24, 36)}}
lr = multivariate_logrank_test(t, ter, e); lr2 = logrank_test(t[ter == "High"], t[ter == "Low"], e[ter == "High"], e[ter == "Low"])
cph = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "high": (ter == "High").astype(int), "mid": (ter == "Intermediate").astype(int)}), "T", "E")
cz = CoxPHFitter().fit(pd.DataFrame({"T": t, "E": e, "z": (risk - risk.mean()) / risk.std()}), "T", "E")
out.update({"tertiles": km, "logrank_3group_p": float(lr.p_value), "logrank_high_vs_low_p": float(lr2.p_value),
            "hr_high_vs_low": float(np.exp(cph.params_["high"])), "hr_high_vs_low_95ci": [float(x) for x in np.exp(cph.confidence_intervals_.loc["high"])],
            "hr_mid_vs_low": float(np.exp(cph.params_["mid"])), "hr_mid_vs_low_95ci": [float(x) for x in np.exp(cph.confidence_intervals_.loc["mid"])],
            "hr_per_sd_risk": float(np.exp(cz.params_["z"])), "hr_per_sd_95ci": [float(x) for x in np.exp(cz.confidence_intervals_.loc["z"])]})
ax.set_xlim(0, 60); ax.set_xlabel("Months after index LLIF"); ax.set_ylabel("Radiographic ASD-free probability")
ax.set_title(f"Out-of-fold predicted-risk tertiles (log-rank p = {lr.p_value:.3f}; HR high vs low = {out['hr_high_vs_low']:.2f})", fontsize=10)
ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(FIG / "fig38_risk_tertiles_km.png"); plt.close(fig)

y = Surv.from_arrays(e.astype(bool), t); kmn = KaplanMeierFitter().fit(t, e); bri = {}
for j, h in enumerate(H[:3]):
    _, bs = brier_score(y, y, np.clip(S[:, j], 1e-6, 1 - 1e-6)[:, None], [h]); _, b0 = brier_score(y, y, np.full((len(t), 1), float(kmn.predict(h))), [h])
    bri[int(h)] = {"brier_model": float(bs[0]), "brier_null_km": float(b0[0]), "IPA": float(1 - bs[0] / b0[0])}
out["brier_ipa"] = bri
cal = {}
for j, h in enumerate(H[:2]):
    ev = (e.astype(bool) & (t <= h)) | (t > h); lab = (e.astype(bool) & (t <= h))[ev]; p = np.clip(1 - S[ev, j], 1e-4, 1 - 1e-4)
    m = LogisticRegression(C=1e6).fit(np.log(p / (1 - p))[:, None], lab.astype(int))
    cal[int(h)] = {"n_evaluable": int(ev.sum()), "slope": float(m.coef_[0][0]), "intercept": float(m.intercept_[0]), "mean_pred": float(p.mean()), "observed": float(lab.mean())}
out["calibration"] = cal

thr = np.arange(0.05, 0.61, 0.01); dca = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
for ax, (j, h) in zip(axes, enumerate([12., 24.])):
    p_ev = 1 - S[:, j]; N = len(t); nbm, nba = [], []; risk_all = 1 - float(kmn.predict(h))
    for th in thr:
        sel = p_ev >= th
        if sel.sum() == 0: nbm.append(0.0)
        else:
            k = KaplanMeierFitter().fit(t[sel], e[sel]); ob = 1 - float(k.predict(h)); nbm.append(ob * sel.sum() / N - (1 - ob) * sel.sum() / N * th / (1 - th))
        nba.append(risk_all - (1 - risk_all) * th / (1 - th))
    nbm, nba = np.array(nbm), np.array(nba)
    ax.plot(thr, nbm, lw=2, color="#2b6cb0", label="RSF (out-of-fold)"); ax.plot(thr, nba, lw=1.5, color="#888", ls="--", label="Intensified surveillance for all")
    ax.axhline(0, color="#333", lw=1, label="Surveillance for none"); ax.set_ylim(-0.05, max(0.25, nbm.max() + 0.03))
    ax.set_xlabel("Threshold probability of radiographic ASD"); ax.set_ylabel("Net benefit"); ax.set_title(f"{int(h)}-month horizon")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    better = thr[nbm > np.maximum(nba, 0) + 1e-9]
    dca[int(h)] = {"thresholds_where_model_beats_both": [float(better.min()), float(better.max())] if len(better) else None,
                   **{f"nb_model_at_{x}": float(np.interp(x, thr, nbm)) for x in (0.2, 0.3)}, **{f"nb_all_at_{x}": float(np.interp(x, thr, nba)) for x in (0.2, 0.3)}}
fig.suptitle("Decision curve analysis: net benefit of using the model to select patients for intensified imaging surveillance", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig39_decision_curve.png"); plt.close(fig)
out["decision_curve"] = dca
json.dump(out, open(EXP / "clinical_metrics_v3.json", "w"), indent=2); print(json.dumps(out, indent=1)[:3000])
