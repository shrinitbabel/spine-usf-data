"""
pipeline_v2 — shared cohort definition and preprocessing for the revised (v2) analysis.

Changes vs the v1 pipeline (honest_cv.py / fix_levels_and_retrain.py):
  * Cohort exclusions (registry n=546 -> analytic cohort):
      - procedure aborted (radiographic ASD column == 'procedure aborted')
      - no ASD determination (REVERIFIED ASD is NaN)
      - age < 18
      - index surgery outside 2014-2022
  * Post-operative SVA (97% missing) and the 'most recent' alignment columns are NOT used.
  * Missing continuous predictors are median-imputed INSIDE each training fold, with a binary
    missingness indicator added for every continuous column that has any missing values
    (instead of the v1 fillna(0)).
  * Rare binary columns (< 5 positives in the training fold) are dropped, continuous columns are
    standardised and compressed to 3 principal components, as in v1.

Everything downstream (CV, calibration, sensitivity analyses, SHAP, bundle export) imports from here
so the cohort and the feature matrix are defined in exactly one place.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
EVENT_COL = "REVERIFIED ASD"
STUDY_START, STUDY_END = pd.Timestamp("2014-01-01"), pd.Timestamp("2022-12-31")
SEED = 42
HORIZONS = np.array([12.0, 24.0, 36.0, 48.0, 60.0])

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
    "Post-op SS", "post PI", "post PT", "post LL",          # post SVA removed (97% missing)
    "infection 1=yes", "DVT  1=yes", "PE  1=yes", "MI 1=yes",
    "femoral palsy (knee extension weakness) 1=yes",
    "hip flexion weakness (iliopsoas weakness)  1=yes",
    "acute thigh paresthesia (immediate post op)", "psoas hematoma",
    "length of hospital stay (d)",
]
POSTOP_FEATURES = [
    "Post-op SS", "post PI", "post PT", "post LL",
    "infection 1=yes", "DVT  1=yes", "PE  1=yes", "MI 1=yes",
    "femoral palsy (knee extension weakness) 1=yes",
    "hip flexion weakness (iliopsoas weakness)  1=yes",
    "acute thigh paresthesia (immediate post op)", "psoas hematoma",
    "length of hospital stay (d)",
]
PREOP_FEATURES = [c for c in FULL_FEATURES if c not in POSTOP_FEATURES]
# previously unused perioperative variables (all available by discharge / first post-op visit)
EXT_FEATURES = ["subsidence_flag", "roussouly_1_2", "roussouly_4", "cage_peek", "staged_flag", "pelvic_fixation",
                "thoracolumbar_junction", "upper_lumbar", "lower_lumbar", "lumbosacral", "construct_span_levels", "alif_text"]
EXT_IMPUTABLE = ["subsidence_flag", "roussouly_1_2", "roussouly_4", "cage_peek"]
NUMERIC = [
    "BMI", "ALIF Count", "Lateral Count",
    "Average PI", "PI-LL angle mismatch", "ABS PI-LL angle mismatch",
    "Post-op SS", "post PI", "post PT", "post LL",
    "length of hospital stay (d)", "levels_fused_count",
]
# columns that are allowed to carry missingness indicators (counts/levels are never missing)
IMPUTABLE = ["BMI", "Average PI", "PI-LL angle mismatch", "ABS PI-LL angle mismatch",
             "Post-op SS", "post PI", "post PT", "post LL", "length of hospital stay (d)"]


def load_registry() -> pd.DataFrame:
    src = ROOT / "cleaned_data_registry_546.csv"
    if not src.exists():
        src = ROOT / "cleaned_data.csv"
    df = pd.read_csv(src)
    df.columns = df.columns.str.strip().str.replace("\n", " ", regex=False)
    df["surgery_date"] = pd.to_datetime(df["Date of Surgery"], errors="coerce")
    df["age_num"] = pd.to_numeric(df["Age"], errors="coerce")
    df["raw_asd"] = df["radiographic adjacent segment disease? (Y/N)"].astype(str).str.strip().str.lower()
    txt = (df["Case/Type of Surgery"].astype(str).str.lower() + " "
           + df["Additional Procedures w/in surgery"].astype(str).str.lower())
    df["pelvic_fixation"] = txt.str.contains(r"pelvi|iliac|s2ai|s2-ai|sacrum").astype(int)
    # ---- extended (previously unused) perioperative variables; NaN where not recorded
    sub = df["subsidence"].astype(str).str.strip().str.lower()
    df["subsidence_flag"] = np.where(sub.isin(["n", "no", "0"]), 0.0,
                            np.where(sub.str.match(r"^(y|yes|1|stage|first|l\d|l\d-)", na=False), 1.0, np.nan))
    rc = df["Roussouly Class"].astype(str).str.strip()
    df["roussouly_1_2"] = np.where(rc == "Class 1/2", 1.0, np.where(rc.str.startswith("Class"), 0.0, np.nan))
    df["roussouly_4"] = np.where(rc == "Class 4", 1.0, np.where(rc.str.startswith("Class"), 0.0, np.nan))
    cage_col = [c for c in df.columns if "PEEK" in c]
    df["cage_peek"] = pd.to_numeric(df[cage_col[0]], errors="coerce") if cage_col else np.nan
    df["staged_flag"] = df["staged procedure? (Y/N)"].astype(str).str.strip().str.upper().str.startswith("Y").astype(float)
    for c in ["thoracolumbar_junction", "upper_lumbar", "lower_lumbar", "lumbosacral", "construct_span_levels", "alif_text"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def apply_exclusions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Sequential exclusions; returns analytic cohort and a flow dict for the flow diagram."""
    flow = {"registry": int(len(df))}
    m_abort = df["raw_asd"].eq("procedure aborted")
    flow["excluded_procedure_aborted"] = int(m_abort.sum()); df = df[~m_abort]
    m_nodet = df[EVENT_COL].isna()
    flow["excluded_no_asd_determination"] = int(m_nodet.sum()); df = df[~m_nodet]
    m_age = df["age_num"] < 18
    flow["excluded_age_lt_18"] = int(m_age.sum()); df = df[~m_age]
    m_date = ~df["surgery_date"].between(STUDY_START, STUDY_END)
    flow["excluded_outside_2014_2022"] = int(m_date.sum()); df = df[~m_date]
    df = df.copy()
    df[EVENT_COL] = df[EVENT_COL].astype(int)
    df["time_surv"] = np.where(df[EVENT_COL] == 1,
                               pd.to_numeric(df["Time Until ASD Diagnosis (months)"], errors="coerce"),
                               pd.to_numeric(df["Time Without_ASD (months)"], errors="coerce"))
    m_time = df["time_surv"].isna()
    flow["excluded_missing_time"] = int(m_time.sum()); df = df[~m_time]
    df = df.reset_index(drop=True)
    df["time_surv"] = df["time_surv"].astype(float)
    flow["analytic_cohort"] = int(len(df)); flow["events"] = int(df[EVENT_COL].sum())
    return df, flow


def load_cohort() -> tuple[pd.DataFrame, dict]:
    df, flow = apply_exclusions(load_registry())
    return df, flow


def encode(df: pd.DataFrame, feats: list[str] = FULL_FEATURES) -> pd.DataFrame:
    """Raw frame -> numeric frame. Continuous columns keep NaN (imputed per fold in fit_pipeline);
    free-text categorical columns are one-hot encoded (drop_first) as in v1."""
    present = [c for c in feats if c in df.columns]
    X = df[present].copy()
    for c in NUMERIC:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    cats = X.select_dtypes(include=["object"]).columns.tolist()
    X = pd.get_dummies(X, columns=cats, drop_first=True)
    num_cols = [c for c in NUMERIC if c in X.columns]
    keep_nan = [c for c in EXT_IMPUTABLE if c in X.columns]   # binary-with-NaN: indicator + mode imputation in Preprocessor
    other = [c for c in X.columns if c not in num_cols and c not in keep_nan]
    X[other] = X[other].fillna(0.0).astype(float)
    return X


class Preprocessor:
    """Fit on a training fold only: missing indicators + median imputation, rare-column drop,
    standardisation and PCA(3) of the continuous block. transform() returns a float matrix and
    the feature names (binary/other columns first, then PC1..PC3)."""

    def __init__(self, n_pca: int = 3, rare_min: int = 5):
        self.n_pca, self.rare_min = n_pca, rare_min

    def fit(self, X: pd.DataFrame):
        self.num = [c for c in NUMERIC if c in X.columns]
        self.ind_cols = [c for c in IMPUTABLE + EXT_IMPUTABLE if c in X.columns and X[c].isna().any()]
        self.medians = X[self.num + [c for c in EXT_IMPUTABLE if c in X.columns]].median()
        Xi = self._impute(X)
        binary = [c for c in Xi.columns if c not in self.num and set(np.unique(Xi[c])) <= {0.0, 1.0}]
        rare = [c for c in binary if Xi[c].sum() < self.rare_min]
        self.keep = [c for c in Xi.columns if c not in rare]
        self.num_keep = [c for c in self.num if c in self.keep]
        self.rest = [c for c in self.keep if c not in self.num_keep]
        self.scaler = StandardScaler().fit(Xi[self.num_keep].values)
        if self.n_pca and self.num_keep:
            self.pca = PCA(n_components=min(self.n_pca, len(self.num_keep)), random_state=SEED).fit(
                self.scaler.transform(Xi[self.num_keep].values))
            self.feature_names = self.rest + [f"pca_num_{i + 1}" for i in range(self.pca.n_components_)]
        else:  # n_pca=0: keep every continuous variable as its own standardised column
            self.pca = None
            self.feature_names = self.rest + list(self.num_keep)
        return self

    def _impute(self, X: pd.DataFrame) -> pd.DataFrame:
        Xi = X.copy()
        for c in self.ind_cols:
            Xi[f"{c}__missing"] = Xi[c].isna().astype(float)
        for c in self.medians.index:
            if c in Xi.columns:
                Xi[c] = Xi[c].fillna(self.medians[c])
        return Xi

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Xi = self._impute(X)
        for c in self.keep:
            if c not in Xi.columns:
                Xi[c] = 0.0
        z = self.scaler.transform(Xi[self.num_keep].values)
        pcs = self.pca.transform(z) if self.pca is not None else z
        rest = Xi[self.rest].astype(float).values
        return np.concatenate([rest, pcs], axis=1)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    def loadings(self) -> pd.DataFrame:
        if self.pca is None:
            return pd.DataFrame(index=self.num_keep)
        return pd.DataFrame(self.pca.components_.T, index=self.num_keep,
                            columns=[f"pca_num_{i + 1}" for i in range(self.pca.n_components_)])


if __name__ == "__main__":
    df, flow = load_cohort()
    print(json.dumps(flow, indent=2))
    X = encode(df)
    pp = Preprocessor().fit(X)
    Z = pp.transform(X)
    print("encoded", X.shape, "-> transformed", Z.shape, "| indicators:", pp.ind_cols)
    print(pp.loadings().round(2))
    json.dump(flow, open(EXP / "cohort_flow_v2.json", "w"), indent=2)
