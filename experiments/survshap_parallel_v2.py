"""
Parallel survSHAP(t) computation (same sample, horizons, B and checkpoint format as survshap_analysis.py,
but patients are distributed across processes). After it finishes, run survshap_analysis.py: it resumes
from the completed checkpoint and only builds the CSV + figures.
"""
from __future__ import annotations
import pickle, time, warnings, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sksurv.util import Surv
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "experiments" / "survshap_checkpoint.npz"
N_JOBS = int(sys.argv[1]) if len(sys.argv) > 1 else 12
HORIZONS = np.array([12., 24., 36., 48., 60.])

bundle = pickle.load(open(ROOT / "models" / "rsf_bundle.pkl", "rb"))
rsf, X, fc = bundle["model"], bundle["X_vals"], bundle["feature_columns"]
rsf.n_jobs = 1  # one process per patient; avoid thread oversubscription inside each worker
df = pd.read_csv(ROOT / "cleaned_data.csv"); df.columns = df.columns.str.strip().str.replace("\n", " ", regex=False)
df["REVERIFIED ASD"] = df["REVERIFIED ASD"].fillna(0).astype(int)
df["time_surv"] = np.where(df["REVERIFIED ASD"] == 1, df["Time Until ASD Diagnosis (months)"], df["Time Without_ASD (months)"])
df = df.dropna(subset=["time_surv"]).reset_index(drop=True)
times = df["time_surv"].astype(float).values; events = df["REVERIFIED ASD"].astype(bool).values
assert len(times) == X.shape[0]
y = Surv.from_arrays(event=events, time=times); X_df = pd.DataFrame(X, columns=fc)

rng = np.random.default_rng(42)
ev_i = np.where(events)[0]; nev_i = np.where(~events)[0]
sample_idx = np.concatenate([rng.choice(ev_i, size=min(30, len(ev_i)), replace=False),
                             rng.choice(nev_i, size=min(30, len(nev_i)), replace=False)])
if CKPT.exists():
    ck = np.load(CKPT, allow_pickle=True)
    assert np.array_equal(ck["sample_idx"], sample_idx) and list(ck["feature_cols"]) == list(fc), "checkpoint belongs to a different model"
    shap_tensor, done_mask = ck["shap_tensor"], ck["done_mask"]
else:
    shap_tensor = np.zeros((len(sample_idx), len(fc), len(HORIZONS)), dtype=np.float32); done_mask = np.zeros(len(sample_idx), dtype=bool)
pending = [i for i in range(len(sample_idx)) if not done_mask[i]]
print(f"{len(pending)} patients pending, {N_JOBS} workers", flush=True)


def one(i):
    from survshap import SurvivalModelExplainer, PredictSurvSHAP
    import warnings; warnings.filterwarnings("ignore")
    gi = sample_idx[i]
    explainer = SurvivalModelExplainer(model=rsf, data=X_df, y=y)
    ps = PredictSurvSHAP(function_type="sf", calculation_method="sampling", aggregation_method="integral", B=25, random_state=42)
    ps.fit(explainer, X_df.iloc[[gi]], timestamps=HORIZONS)
    res = ps.result
    feat_col = "variable_name" if "variable_name" in res.columns else "variable"
    t_cols = [c for c in res.columns if c.startswith("t = ")]
    t_vals = np.array([float(c.replace("t = ", "")) for c in t_cols])
    nearest = [t_cols[int(np.argmin(np.abs(t_vals - h)))] for h in HORIZONS]
    out = np.zeros((len(fc), len(HORIZONS)), dtype=np.float32)
    for j, fname in enumerate(fc):
        row = res[res[feat_col] == fname]
        if len(row):
            out[j] = np.abs(row[nearest].values[0].astype(float))
    return i, out


t0 = time.time()
# process in chunks so the checkpoint is updated progressively
CH = N_JOBS
for s in range(0, len(pending), CH):
    chunk = pending[s:s + CH]
    results = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(one)(i) for i in chunk)
    for i, out in results:
        shap_tensor[i] = out; done_mask[i] = True
    np.savez(CKPT, shap_tensor=shap_tensor, done_mask=done_mask, sample_idx=sample_idx, horizons=HORIZONS, feature_cols=np.array(fc, dtype=object))
    done = int(done_mask.sum()); el = time.time() - t0
    print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(sample_idx)} done | {el/60:.1f} min elapsed | ETA {(el/max(1,len(chunk)+s))*(len(pending)-s-len(chunk))/60:.1f} min", flush=True)
print("checkpoint complete ->", CKPT)
