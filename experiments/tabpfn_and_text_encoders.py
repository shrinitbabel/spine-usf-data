"""
(a) TabPFN (tabular foundation model, in-context learning) on the 12- and 24-month radiographic-ASD labels
    among evaluable patients (event by h, or followed beyond h), 10-fold OOF; compared with RSF OOF risk on the
    same patients (AUC) and as a risk score against the full survival data (C-index).
(b) skrub text encoders (GapEncoder / MinHash via TableVectorizer) for the free-text operative description, within
    folds, feeding RSF; and category_encoders target encoding (CatBoost encoder, fit on training fold only).
Outputs: experiments/tabpfn_and_text_encoders.json
"""
from __future__ import annotations
import sys, json, warnings, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sksurv.metrics import concordance_index_censored
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
from models_v2 import rsf_factory
warnings.filterwarnings("ignore")
SEED = 42; EXP = pv.EXP
df, _ = pv.load_cohort(); t = df["time_surv"].values; e = df[pv.EVENT_COL].values.astype(int)
FOLDS = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(np.zeros(len(df)), e))
TEXT = ["Case/Type of Surgery", "Additional Procedures w/in surgery"]
res = {}

# ---------- reference RSF OOF (v2 features, no text, raw continuous) and with text dummies (v2 default)
def rsf_oof(X, prep_kw=None, extra=None):
    oof = np.full(len(df), np.nan)
    for tr, te in FOLDS:
        pp = pv.Preprocessor(**(prep_kw or {})).fit(X.iloc[tr]); Xa, Xb = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te])
        if extra is not None:
            Ea, Eb = extra(tr, te); Xa, Xb = np.hstack([Xa, Ea]), np.hstack([Xb, Eb])
        oof[te] = rsf_factory().fit(Xa, t[tr], e[tr]).predict_risk(Xb)
    return oof
X_v2 = pv.encode(df, pv.FULL_FEATURES)
X_notext = pv.encode(df, [c for c in pv.FULL_FEATURES if c not in TEXT] + pv.EXT_FEATURES)
oof_ref = rsf_oof(X_notext, {"n_pca": 0})
res["RSF_ext_notext_raw"] = float(concordance_index_censored(e.astype(bool), t, oof_ref)[0]); print("RSF ref C", round(res["RSF_ext_notext_raw"], 3), flush=True)

# ---------- (b) skrub encoders for the free text
try:
    from skrub import GapEncoder, MinHashEncoder
    text = (df[TEXT[0]].astype(str) + " | " + df[TEXT[1]].astype(str)).values
    for name, enc_f in [("skrub GapEncoder(10)", lambda: GapEncoder(n_components=10, random_state=SEED)), ("skrub MinHashEncoder(20)", lambda: MinHashEncoder(n_components=20))]:
        def extra(tr, te, enc_f=enc_f):
            enc = enc_f().fit(text[tr].reshape(-1, 1)) if False else enc_f().fit(pd.Series(text[tr]))
            return enc.transform(pd.Series(text[tr])), enc.transform(pd.Series(text[te]))
        oof = rsf_oof(X_notext, {"n_pca": 0}, extra); res[f"RSF + {name} text features"] = float(concordance_index_censored(e.astype(bool), t, oof)[0])
        print(name, round(res[f"RSF + {name} text features"], 3), flush=True)
except Exception as ex:
    print("skrub failed:", type(ex).__name__, ex)

# ---------- (b2) target encoding of the raw text categories (CatBoost encoder, fit on training fold only, 24-mo label)
try:
    import category_encoders as ce
    lab24 = ((e == 1) & (t <= 24)).astype(int)
    def extra_te(tr, te):
        enc = ce.CatBoostEncoder(cols=TEXT, random_state=SEED).fit(df.iloc[tr][TEXT].astype(str), lab24[tr])
        return enc.transform(df.iloc[tr][TEXT].astype(str)).values, enc.transform(df.iloc[te][TEXT].astype(str)).values
    oof = rsf_oof(X_notext, {"n_pca": 0}, extra_te); res["RSF + CatBoost target-encoded text (24-mo label)"] = float(concordance_index_censored(e.astype(bool), t, oof)[0])
    print("CatBoost TE", round(res["RSF + CatBoost target-encoded text (24-mo label)"], 3), flush=True)
except Exception as ex:
    print("category_encoders failed:", type(ex).__name__, ex)

# ---------- (a) TabPFN on horizon labels
try:
    from tabpfn import TabPFNClassifier
    for h in (12.0, 24.0):
        ev = ((e == 1) & (t <= h)); ok = ev | (t > h)
        p = np.full(len(df), np.nan); t0 = time.time()
        for tr, te in FOLDS:
            tr_ok = tr[ok[tr]]; te_ok = te[ok[te]]
            if len(te_ok) == 0: continue
            pp = pv.Preprocessor(n_pca=0).fit(X_notext.iloc[tr_ok]); Xa, Xb = pp.transform(X_notext.iloc[tr_ok]), pp.transform(X_notext.iloc[te_ok])
            clf = TabPFNClassifier(device="cpu", random_state=SEED); clf.fit(Xa, ev[tr_ok].astype(int)); p[te_ok] = clf.predict_proba(Xb)[:, 1]
        m = ~np.isnan(p)
        auc_tab = roc_auc_score(ev[m], p[m]); auc_rsf = roc_auc_score(ev[m], oof_ref[m])
        c_tab = concordance_index_censored(e[m].astype(bool), t[m], p[m])[0]; c_rsf = concordance_index_censored(e[m].astype(bool), t[m], oof_ref[m])[0]
        res[f"TabPFN {int(h)}mo"] = {"n_evaluable": int(m.sum()), "auc_tabpfn": float(auc_tab), "auc_rsf_same_patients": float(auc_rsf),
                                     "c_tabpfn_prob_as_risk": float(c_tab), "c_rsf_same_patients": float(c_rsf), "seconds": round(time.time() - t0)}
        print(f"TabPFN {int(h)}mo: AUC {auc_tab:.3f} vs RSF {auc_rsf:.3f} | C {c_tab:.3f} vs {c_rsf:.3f} (n={m.sum()})", flush=True)
except Exception as ex:
    print("TabPFN failed:", type(ex).__name__, ex)

json.dump(res, open(EXP / "tabpfn_and_text_encoders.json", "w"), indent=2)
print("saved ->", EXP / "tabpfn_and_text_encoders.json")
