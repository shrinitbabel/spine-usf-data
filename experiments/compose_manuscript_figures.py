"""Assemble manuscript Figures 1-5 (multi-panel composites) from the regenerated figure files.
Output: figures/manuscript/Figure1.png ... Figure5.png (Figure 6 = interface screenshot, unchanged),
plus SupplementalFigure1-3.png (flow diagram, risk-tertile KM, decision curve)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent; FIG = ROOT / "figures"; OUT = FIG / "manuscript"; OUT.mkdir(exist_ok=True)
W = 3000  # target width in px
try:
    FONT = ImageFont.truetype("arialbd.ttf", 72)
except Exception:
    FONT = ImageFont.load_default()


def load(name): return Image.open(FIG / name).convert("RGB")
def fit_w(im, w): return im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
def fit_h(im, h): return im.resize((int(im.width * h / im.height), h), Image.LANCZOS)
def label(im, letter, xy=(15, 10)):
    d = ImageDraw.Draw(im); d.text(xy, letter, fill="black", font=FONT); return im
def hstack(ims, gap=40):
    h = max(i.height for i in ims); out = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h), "white"); x = 0
    for i in ims: out.paste(i, (x, 0)); x += i.width + gap
    return out
def vstack(ims, gap=40):
    w = max(i.width for i in ims); out = Image.new("RGB", (w, sum(i.height for i in ims) + gap * (len(ims) - 1)), "white"); y = 0
    for i in ims: out.paste(i, (0, y)); y += i.height + gap
    return out
def save(im, name): fit_w(im, W).save(OUT / name, dpi=(300, 300)); print("saved", name, fit_w(im, W).size)


# Figure 1: graphical abstract / pipeline overview
save(load("fig01_graphical_abstract.png"), "Figure1.png")
# Figure 2: (A) KM, (B) event/censoring histogram
a, b = load("fig01_cohort_overview.png"), load("fig03_event_timing.png"); h = min(a.height, b.height)
save(hstack([label(fit_h(a, h), "A"), label(fit_h(b, h), "B")]), "Figure2.png")
# Figure 3: learner comparison + ensembles (already 2 panels A/B)
save(load("fig13_all_models_comparison.png"), "Figure3.png")
# Figure 4: (A) per-fold C-index, (B) time-dependent AUC; (C-F) calibration 2x2
a, b, c = load("fig06_cindex_per_fold.png"), load("fig07_time_dep_auc.png"), load("fig08_calibration_RSF.png")
left_w = 1400; left = vstack([label(fit_w(a, left_w), "A"), label(fit_w(b, left_w), "B")])
right = fit_h(c, left.height); d = ImageDraw.Draw(right)
for letter, (fx, fy) in zip("CDEF", [(0.0, 0.05), (0.5, 0.05), (0.0, 0.52), (0.5, 0.52)]):
    d.text((int(fx * right.width) + 10, int(fy * right.height)), letter, fill="black", font=FONT)
save(hstack([left, right]), "Figure4.png")
# Figure 5: (A) SHAP summary, (B) rank shift; (C) PCA loadings full width
a, b, c = load("fig14_shap_summary.png"), load("fig36_rank_shift_12_to_60.png"), load("fig10_pca_loadings.png")
h = min(a.height, b.height); top = hstack([label(fit_h(a, h), "A"), label(fit_h(b, h), "B")])
save(vstack([top, label(fit_w(c, int(top.width * 0.7)), "C")]), "Figure5.png")
# Supplemental
save(load("figS1_participant_flow.png"), "SupplementalFigure1.png")
save(label(load("fig38_risk_tertiles_km.png"), ""), "SupplementalFigure2.png")
save(load("fig39_decision_curve.png"), "SupplementalFigure3.png")
