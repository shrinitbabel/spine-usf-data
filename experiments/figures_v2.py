"""v2 figures that the v1 scripts cannot produce:
  fig13_all_models_comparison.png  (A) all 15 learners + ensemble, pooled OOF C-index with bootstrap 95% CI
                                   (B) rank-average ensembles vs RSF alone
  fig07_time_dep_auc.png           RSF pooled OOF time-dependent AUC with bootstrap 95% CI band (replaces fold-SD version)
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EXP, FIG = ROOT / "experiments", ROOT / "figures"
bench = json.load(open(EXP / "v3_benchmark.json"))["benchmark"]
ext = json.load(open(EXP / "extended_results.json"))
PRETTY = {"RSF": "Random survival forest", "ExtraSurvivalTrees": "Extra survival trees", "SurvivalTree": "Single survival tree",
          "GBSA": "Gradient boosting (Cox loss)", "CWGB": "Componentwise gradient boosting", "Coxnet": "Elastic-net Cox",
          "XGB_Cox": "XGBoost (Cox)", "XGB_AFT": "XGBoost (AFT)", "SSVM_linear": "Survival SVM (linear)", "SSVM_rbf": "Survival SVM (RBF)",
          "DeepSurv": "DeepSurv", "DeepHit": "DeepHit", "NnetSurvival": "Nnet-survival", "MTLR": "MTLR", "PCHazard": "PC-Hazard",
          "Ensemble": "Ensemble (RSF + DeepSurv)"}
FAMILY = {"RSF": "tree", "ExtraSurvivalTrees": "tree", "SurvivalTree": "tree", "GBSA": "boost", "CWGB": "boost", "XGB_Cox": "boost", "XGB_AFT": "boost",
          "Coxnet": "linear", "SSVM_linear": "kernel", "SSVM_rbf": "kernel", "DeepSurv": "nn", "DeepHit": "nn", "NnetSurvival": "nn", "MTLR": "nn",
          "PCHazard": "nn", "Ensemble": "ens"}
COL = {"tree": "#2b6cb0", "boost": "#2f855a", "linear": "#718096", "kernel": "#b7791f", "nn": "#c53030", "ens": "#6b46c1"}

names = sorted(bench, key=lambda m: bench[m]["pooled_oof_cindex"])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.5, 1]})
y = np.arange(len(names))
for i, m in enumerate(names):
    r = bench[m]; c = r["pooled_oof_cindex"]; lo, hi = r["cindex_95ci"]
    ax1.barh(i, c, color=COL[FAMILY[m]], alpha=0.85, hatch="//" if m == "Ensemble" else None, edgecolor="white")
    ax1.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="none", ecolor="#222222", capsize=3, lw=1)
    ax1.text(hi + 0.004, i, f"{c:.3f}", va="center", fontsize=8.5)
ax1.set_yticks(y); ax1.set_yticklabels([PRETTY[m] for m in names], fontsize=9)
ax1.axvline(0.5, color="#999999", ls=":", lw=1); ax1.set_xlim(0.40, 0.70)
ax1.set_xlabel("Pooled out-of-fold C-index (95% bootstrap CI)")
ax1.set_title("(A) All evaluated survival learners", loc="left", fontsize=11, fontweight="bold")
from matplotlib.patches import Patch
ax1.legend(handles=[Patch(color=COL[k], label=l) for k, l in [("tree", "Tree ensembles"), ("boost", "Boosting"), ("linear", "Penalized Cox"),
                                                                ("kernel", "Kernel SVM"), ("nn", "Neural networks"), ("ens", "Ensemble")]],
           loc="lower right", fontsize=8, frameon=False)
ax1.grid(axis="x", alpha=0.3); ax1.spines[["top", "right"]].set_visible(False)

ens = ext["ensembles"]; rsf_c = bench["RSF"]["pooled_oof_cindex"]
keys = ["RSF+DeepSurv", "RSF+GBSA", "RSF+CWGB", "RSF+Coxnet", "RSF+GBSA+DeepSurv", "RSF+GBSA+Coxnet+CWGB+DeepSurv"]
labels = ["RSF alone", "+ DeepSurv", "+ GBSA", "+ CWGB", "+ Coxnet", "+ DeepSurv + GBSA", "All five"]
vals = [rsf_c] + [ens[k] for k in keys]
ax2.barh(np.arange(len(vals))[::-1], vals, color=["#2b6cb0"] + ["#6b46c1"] * len(keys), alpha=0.85)
for i, v in enumerate(vals): ax2.text(v + 0.002, len(vals) - 1 - i, f"{v:.3f}", va="center", fontsize=8.5)
ax2.set_yticks(np.arange(len(vals))[::-1]); ax2.set_yticklabels(labels, fontsize=9)
ax2.axvline(rsf_c, color="#2b6cb0", ls="--", lw=1); ax2.set_xlim(0.50, 0.65)
ax2.set_xlabel("Pooled out-of-fold C-index"); ax2.set_title("(B) Rank-average ensembles vs RSF alone", loc="left", fontsize=11, fontweight="bold")
ax2.grid(axis="x", alpha=0.3); ax2.spines[["top", "right"]].set_visible(False)
fig.suptitle("Model selection: discrimination across all candidate survival learners (10-fold CV x 5 MICE imputations, n = 546)", fontsize=12)
fig.tight_layout(); fig.savefig(FIG / "fig13_all_models_comparison.png", bbox_inches="tight"); plt.close(fig)

# time-dependent AUC with bootstrap CI (RSF, plus the next-best tree/boosting learners as thin lines)
fig, ax = plt.subplots(figsize=(7, 4.6), dpi=300)
for m, lw, alpha in [("RSF", 2.4, 1.0), ("ExtraSurvivalTrees", 1.2, 0.7), ("XGB_Cox", 1.2, 0.7), ("CWGB", 1.2, 0.7), ("DeepSurv", 1.2, 0.7)]:
    r = bench[m]; hs = sorted(int(h) for h in r["pooled_oof_auc"]); a = [r["pooled_oof_auc"][str(h)] for h in hs]
    ax.plot(hs, a, "-o", lw=lw, alpha=alpha, ms=4, color=COL[FAMILY[m]] if m != "ExtraSurvivalTrees" else "#63b3ed", label=PRETTY[m])
    if m == "RSF":
        lo = [r["auc_95ci"][str(h)][0] for h in hs]; hi = [r["auc_95ci"][str(h)][1] for h in hs]
        ax.fill_between(hs, lo, hi, color=COL["tree"], alpha=0.15, label="RSF 95% bootstrap CI")
ax.axhline(0.5, color="#999999", ls=":", lw=1)
ax.set_xlabel("Prediction horizon (months)"); ax.set_ylabel("Cumulative/dynamic AUC (pooled out-of-fold)")
ax.set_ylim(0.35, 0.75); ax.set_xticks([12, 24, 36, 48, 60]); ax.grid(alpha=0.3); ax.legend(fontsize=8, frameon=False, loc="upper right")
ax.set_title("Time-dependent discrimination across horizons", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig07_time_dep_auc.png", bbox_inches="tight"); plt.close(fig)
print("saved fig13_all_models_comparison.png, fig07_time_dep_auc.png")
