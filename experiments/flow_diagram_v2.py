"""Supplemental Figure 1: participant flow diagram from experiments/cohort_flow_v2.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
flow = json.load(open(ROOT / "experiments" / "cohort_flow_v2.json"))
n_excl = flow["registry"] - flow["analytic_cohort"]

fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=300)
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

def box(x, y, w, h, text, fc="#f4f6fa", fs=9.5, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#333333", lw=1.0))
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.32 - i * 0.36, ln, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (i == 0 and bold_first) else "normal", color="#111111")

def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333333"))

box(2.0, 8.4, 6.0, 1.2, f"Departmental LLIF registry, 2014-2022\nn = {flow['registry']} consecutive patients", fc="#e8eef8")
arrow(5.0, 8.4, 5.0, 7.0)
box(1.6, 4.9, 6.8, 2.1,
    f"Excluded (n = {n_excl})\n"
    f"Index procedure aborted: {flow['excluded_procedure_aborted']}\n"
    f"No postoperative imaging determination of ASD status: {flow['excluded_no_asd_determination']}\n"
    f"Age < 18 years: {flow['excluded_age_lt_18']}\n"
    f"Index surgery outside study period: {flow['excluded_outside_2014_2022']}", fc="#fbf1ec", fs=8.6)
arrow(5.0, 4.9, 5.0, 4.1)
box(2.0, 2.9, 6.0, 1.2, f"Analytic cohort\nn = {flow['analytic_cohort']} ({flow['events']} radiographic ASD events, "
                        f"{100 * flow['events'] / flow['analytic_cohort']:.1f}%)", fc="#e8f5ec")
arrow(5.0, 2.9, 5.0, 1.9)
box(1.2, 0.5, 7.6, 1.4, "10-fold stratified cross-validation (all patients in every analysis)\n"
                        "Imputation, encoding, scaling, and PCA fit within each training fold\n"
                        "Final model refit on the full analytic cohort for explainability", fc="#f4f6fa", fs=8.6, bold_first=False)
fig.savefig(ROOT / "figures" / "figS1_participant_flow.png", bbox_inches="tight")
fig.savefig(ROOT / "figures" / "figS1_participant_flow.pdf", bbox_inches="tight")
print("saved figures/figS1_participant_flow.png")
