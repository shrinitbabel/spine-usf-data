"""Supplemental Figure 1 (final analysis): participant flow, 546-patient registry, no exclusions."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "cleaned_data.csv"); n = len(df)
ev = int(df["REVERIFIED ASD"].fillna(0).astype(int).sum()); nodet = int(df["REVERIFIED ASD"].isna().sum())
age = pd.to_numeric(df["Age"], errors="coerce"); n_minor = int((age < 18).sum())
d = pd.to_datetime(df["Date of Surgery"], errors="coerce"); n_2023 = int((d > "2022-12-31").sum())
fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=300); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
def box(x, y, w, h, lines, fc, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#333", lw=1))
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.34 - i * 0.37, ln, ha="center", va="center", fontsize=fs, fontweight="bold" if i == 0 else "normal")
def arrow(y0, y1): ax.annotate("", xy=(5, y1), xytext=(5, y0), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333"))
box(2.0, 8.4, 6.0, 1.2, ["Departmental LLIF registry", f"n = {n} consecutive patients (index surgery 2014-2023)"], "#e8eef8")
arrow(8.4, 7.4)
box(1.2, 5.3, 7.6, 2.1, ["Analytic cohort: all registry patients (no exclusions)", f"n = {n}; {ev} radiographic ASD events ({100*ev/n:.1f}%)",
                          f"Includes {n_minor} patient aged < 18 years, {n_2023} index surgery in 2023,", f"and {nodet} patients without an imaging determination (censored at last contact)"], "#e8f5ec", fs=8.6)
arrow(5.3, 4.3)
box(1.2, 2.6, 7.6, 1.7, ["10-fold stratified cross-validation", "Multiple imputation (MICE, m = 5), encoding, scaling, and PCA", "fit within each training fold"], "#f4f6fa", fs=8.6)
arrow(2.6, 1.8)
box(1.2, 0.5, 7.6, 1.3, ["Final model refit on the full cohort", "for explainability analyses"], "#f4f6fa", fs=8.6)
fig.savefig(ROOT / "figures" / "figS1_participant_flow.png", bbox_inches="tight"); fig.savefig(ROOT / "figures" / "figS1_participant_flow.pdf", bbox_inches="tight")
print("saved figS1", n, ev, nodet, n_minor, n_2023)
