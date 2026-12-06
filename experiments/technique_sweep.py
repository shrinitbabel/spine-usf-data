"""
Technique sweep (run in .venv_explore). Every technique is applied INSIDE the training fold of the same honest
10-fold split (seed 42) on the 538-patient cohort; the score is the pooled out-of-fold Harrell C-index on the full
survival data (for classification-style methods the predicted 24-month event probability is used as the risk score,
and the 24-month AUC among evaluable patients is reported as well). Base representation = v2 features + extended
perioperative variables, free-text dummies removed, raw standardised continuous (the "ext/notext/raw" design).

Techniques (each guarded by try/except; results are appended to experiments/technique_sweep.json as they finish):
  feature-engine   : equal-frequency discretisation + winsorising + rare-label grouping -> RSF
  category_encoders: WoE and leave-one-out encoding of the two free-text columns (24-mo label) -> RSF
  autofeat         : non-linear feature synthesis (24-mo label) -> RSF
  OpenFE           : automated feature generation + selection (24-mo label) -> RSF
  golden features  : MLJAR-style pairwise differences/ratios of top continuous features (inner-selected) -> RSF
  BorutaShap       : SHAP-based Boruta selection (XGB, 24-mo label) -> RSF
  sklearn-genetic  : GA feature selection (XGB, 24-mo label) -> RSF
  Optuna           : TPE tuning of RSF (inner 3-fold) per outer fold (nested-honest)
  FLAML            : AutoML classifier at 24 months (60 s budget per fold)
  TabNet           : pytorch-tabnet classifier at 24 months
  ADASYN           : imbalanced-learn ADASYN + XGB classifier at 24 months
  SDV              : GaussianCopula / CTGAN / TVAE synthetic rows (X, time, event) appended to the training fold -> RSF
  ForestDiffusion  : XGBoost-diffusion synthetic rows appended -> RSF
  Cleanlab         : confident-learning label-issue detection on the 24-mo label; RSF trained without flagged rows
"""
from __future__ import annotations
import sys, json, time, warnings, re, traceback
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sksurv.metrics import concordance_index_censored
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_v2 as pv
warnings.filterwarnings("ignore")
SEED = 42; EXP = pv.EXP; OUT = EXP / "technique_sweep.json"
TEXT = ["Case/Type of Surgery", "Additional Procedures w/in surgery"]
res = json.load(open(OUT)) if OUT.exists() else {}

df, _ = pv.load_cohort(); t = df["time_surv"].values; e = df[pv.EVENT_COL].values.astype(int)
FOLDS = list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(np.zeros(len(df)), e))
X = pv.encode(df, [c for c in pv.FULL_FEATURES if c not in TEXT] + pv.EXT_FEATURES)
lab24 = ((e == 1) & (t <= 24)).astype(int); ok24 = ((e == 1) & (t <= 24)) | (t > 24)
NUM = [c for c in pv.NUMERIC if c in X.columns]


def rsf(**kw):
    p = dict(n_estimators=300, min_samples_split=4, min_samples_leaf=12, max_features="sqrt", n_jobs=8, random_state=SEED); p.update(kw)
    return RandomSurvivalForest(**p)
def fit_rsf(Xa, ta, ea, **kw): return rsf(**kw).fit(Xa, Surv.from_arrays(ea.astype(bool), ta))
def pooled_c(oof, m=None):
    m = np.ones(len(oof), bool) if m is None else m
    return float(concordance_index_censored(e[m].astype(bool), t[m], oof[m])[0])
def save(name, value):
    res[name] = value; json.dump(res, open(OUT, "w"), indent=2); print(f"{name:60s} -> {value}", flush=True)
def prep(tr, te):
    pp = pv.Preprocessor(n_pca=0).fit(X.iloc[tr]); return pp, pp.transform(X.iloc[tr]), pp.transform(X.iloc[te]), pp.feature_names


def run(name, fn):
    if name in res: print("skip (done):", name); return
    t0 = time.time()
    try:
        oof = np.full(len(df), np.nan); extra = {}
        for tr, te in FOLDS:
            oof[te] = fn(tr, te, extra)
        out = {"pooled_c": pooled_c(oof), "seconds": round(time.time() - t0)}
        m = ok24 & ~np.isnan(oof)
        out["auc24_evaluable"] = float(roc_auc_score(lab24[m], oof[m])); out.update({k: v for k, v in extra.items() if not k.startswith("_")})
        save(name, out)
    except Exception as ex:
        save(name, {"error": f"{type(ex).__name__}: {str(ex)[:200]}", "trace": traceback.format_exc()[-600:]})


def main():
    # ---------------------------------------------------------------- baseline
    def f_base(tr, te, extra):
        pp, Xa, Xb, _ = prep(tr, te); return fit_rsf(Xa, t[tr], e[tr]).predict(Xb)
    run("baseline RSF (ext, no text, raw)", f_base)

    # ---------------------------------------------------------------- feature-engine
    def f_fe(tr, te, extra):
        from feature_engine.discretisation import EqualFrequencyDiscretiser
        from feature_engine.outliers import Winsorizer
        pp, Xa, Xb, names = prep(tr, te)
        Da, Db = pd.DataFrame(Xa, columns=names), pd.DataFrame(Xb, columns=names)
        num = [c for c in NUM if c in names]
        w = Winsorizer(capping_method="quantiles", tail="both", fold=0.02, variables=num).fit(Da); Da, Db = w.transform(Da), w.transform(Db)
        d = EqualFrequencyDiscretiser(q=5, variables=num, return_object=False).fit(Da)
        Da2, Db2 = d.transform(Da), d.transform(Db)
        Da2.columns = [f"{c}_bin" if c in num else c for c in Da2.columns]; Db2.columns = Da2.columns
        A = pd.concat([Da, Da2[[c for c in Da2.columns if c.endswith("_bin")]]], axis=1); B = pd.concat([Db, Db2[[c for c in Db2.columns if c.endswith("_bin")]]], axis=1)
        return fit_rsf(A.values, t[tr], e[tr]).predict(B.values)
    run("feature-engine winsorise + discretise -> RSF", f_fe)

    # ---------------------------------------------------------------- category_encoders on free text
    def make_ce(kind):
        def f(tr, te, extra):
            import category_encoders as ce
            pp, Xa, Xb, _ = prep(tr, te)
            enc = (ce.WOEEncoder(cols=TEXT, random_state=SEED) if kind == "woe" else ce.LeaveOneOutEncoder(cols=TEXT, random_state=SEED, sigma=0.05))
            enc.fit(df.iloc[tr][TEXT].astype(str), lab24[tr])
            A = np.hstack([Xa, enc.transform(df.iloc[tr][TEXT].astype(str)).values]); B = np.hstack([Xb, enc.transform(df.iloc[te][TEXT].astype(str)).values])
            return fit_rsf(A, t[tr], e[tr]).predict(B)
        return f
    run("category_encoders WoE text -> RSF", make_ce("woe"))
    run("category_encoders leave-one-out text -> RSF", make_ce("loo"))

    # ---------------------------------------------------------------- autofeat
    def f_autofeat(tr, te, extra):
        from autofeat import AutoFeatClassifier
        pp, Xa, Xb, names = prep(tr, te)
        num = [c for c in NUM if c in names]; idx = [names.index(c) for c in num]
        af = AutoFeatClassifier(feateng_steps=1, featsel_runs=2, n_jobs=4, verbose=0)
        Da = pd.DataFrame(Xa[:, idx], columns=[re.sub(r"[^0-9a-zA-Z_]", "_", c) for c in num])
        Fa = af.fit_transform(Da, lab24[tr]); Fb = af.transform(pd.DataFrame(Xb[:, idx], columns=Da.columns))
        new = [c for c in Fa.columns if c not in Da.columns]; extra["n_new_features"] = len(new)
        A = np.hstack([Xa, Fa[new].values]); B = np.hstack([Xb, Fb[new].values])
        return fit_rsf(A, t[tr], e[tr]).predict(B)
    run("autofeat non-linear synthesis (24-mo label) -> RSF", f_autofeat)

    # ---------------------------------------------------------------- OpenFE
    def f_openfe(tr, te, extra):
        from openfe import OpenFE, transform
        pp, Xa, Xb, names = prep(tr, te)
        cols = [f"f{i}" for i in range(len(names))]
        Da, Db = pd.DataFrame(Xa, columns=cols), pd.DataFrame(Xb, columns=cols)
        ofe = OpenFE(); feats = ofe.fit(data=Da, label=pd.DataFrame(lab24[tr]), n_jobs=4, task="classification", verbose=False, n_data_blocks=2)
        A, B = transform(Da, Db, feats[:20], n_jobs=4); extra["n_new_features"] = min(20, len(feats))
        return fit_rsf(A.values, t[tr], e[tr]).predict(B.values)
    run("OpenFE automated features (top 20) -> RSF", f_openfe)

    # ---------------------------------------------------------------- golden features (MLJAR-style)
    def f_golden(tr, te, extra):
        pp, Xa, Xb, names = prep(tr, te)
        num = [c for c in NUM if c in names]; idx = [names.index(c) for c in num]
        from itertools import combinations
        cands = []
        for i, j in combinations(idx, 2):
            cands.append(("diff", i, j)); cands.append(("ratio", i, j))
        def make(Z, op, i, j): return Z[:, i] - Z[:, j] if op == "diff" else Z[:, i] / (np.abs(Z[:, j]) + 1.0)
        # inner selection: univariate C-index of each candidate on an inner split
        from sklearn.model_selection import train_test_split
        a, b = train_test_split(np.arange(len(tr)), test_size=0.3, random_state=SEED, stratify=e[tr])
        scores = [abs(concordance_index_censored(e[tr][b].astype(bool), t[tr][b], make(Xa[b], *c))[0] - 0.5) for c in cands]
        top = [cands[k] for k in np.argsort(scores)[::-1][:10]]
        A = np.hstack([Xa] + [make(Xa, *c)[:, None] for c in top]); B = np.hstack([Xb] + [make(Xb, *c)[:, None] for c in top])
        return fit_rsf(A, t[tr], e[tr]).predict(B)
    run("golden features (top-10 pairwise diff/ratio, inner-selected) -> RSF", f_golden)

    # ---------------------------------------------------------------- BorutaShap
    def f_borutashap(tr, te, extra):
        import scipy.stats as _ss
        if not hasattr(_ss, "binom_test"):   # removed in scipy>=1.12; BorutaShap still imports it
            _ss.binom_test = lambda x, n=None, p=0.5, alternative="two-sided": _ss.binomtest(int(x), int(n), p, alternative=alternative).pvalue
        from BorutaShap import BorutaShap
        from xgboost import XGBClassifier
        pp, Xa, Xb, names = prep(tr, te)
        cols = [f"f{i}" for i in range(len(names))]
        m = ok24[tr]
        from sklearn.ensemble import RandomForestClassifier
        bs = BorutaShap(model=RandomForestClassifier(n_estimators=200, max_depth=5, n_jobs=4, random_state=SEED), importance_measure="shap", classification=True)
        bs.fit(X=pd.DataFrame(Xa[m], columns=cols), y=lab24[tr][m], n_trials=40, sample=False, train_or_test="test", normalize=True, verbose=False, random_state=SEED)
        keep = [cols.index(c) for c in list(bs.accepted) + list(bs.tentative)]
        if len(keep) < 5: keep = list(range(len(cols)))
        extra.setdefault("_k", []).append(len(keep)); extra["mean_features_kept"] = float(np.mean(extra["_k"]))
        return fit_rsf(Xa[:, keep], t[tr], e[tr]).predict(Xb[:, keep])
    run("BorutaShap selection (XGB, 24-mo label) -> RSF", f_borutashap)

    # ---------------------------------------------------------------- sklearn-genetic-opt
    def f_ga(tr, te, extra):
        from sklearn_genetic import GAFeatureSelectionCV
        from xgboost import XGBClassifier
        pp, Xa, Xb, names = prep(tr, te); m = ok24[tr]
        ga = GAFeatureSelectionCV(estimator=XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, n_jobs=2, verbosity=0, random_state=SEED),
                                  cv=3, scoring="roc_auc", population_size=20, generations=8, n_jobs=4, verbose=False, keep_top_k=1, elitism=True, max_features=40)
        ga.fit(Xa[m], lab24[tr][m]); keep = np.where(ga.support_)[0]
        if len(keep) < 5: keep = np.arange(Xa.shape[1])
        extra.setdefault("_k", []).append(len(keep)); extra["mean_features_kept"] = float(np.mean(extra["_k"]))
        return fit_rsf(Xa[:, keep], t[tr], e[tr]).predict(Xb[:, keep])
    run("sklearn-genetic-opt GA selection (XGB, 24-mo label) -> RSF", f_ga)

    # ---------------------------------------------------------------- Optuna tuning of RSF (nested-honest)
    def f_optuna(tr, te, extra):
        import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
        pp, Xa, Xb, _ = prep(tr, te); ta, ea = t[tr], e[tr]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(Xa, ea))
        def objective(trial):
            kw = dict(min_samples_leaf=trial.suggest_int("leaf", 2, 30), max_features=trial.suggest_float("mf", 0.05, 0.7),
                      min_samples_split=trial.suggest_int("split", 2, 20), n_estimators=200)
            o = np.full(len(tr), np.nan)
            for a, b in inner: o[b] = fit_rsf(Xa[a], ta[a], ea[a], **kw).predict(Xa[b])
            return concordance_index_censored(ea.astype(bool), ta, o)[0]
        st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)); st.optimize(objective, n_trials=30)
        p = st.best_params; extra.setdefault("_p", []).append(p)
        return fit_rsf(Xa, ta, ea, min_samples_leaf=p["leaf"], max_features=p["mf"], min_samples_split=p["split"], n_estimators=400).predict(Xb)
    run("Optuna TPE-tuned RSF (30 trials, inner 3-fold)", f_optuna)

    # ---------------------------------------------------------------- FLAML AutoML at 24 months
    def f_flaml(tr, te, extra):
        from flaml import AutoML
        pp, Xa, Xb, _ = prep(tr, te); m = ok24[tr]
        am = AutoML(); am.fit(Xa[m], lab24[tr][m], task="classification", metric="roc_auc", time_budget=60, verbose=0, seed=SEED, n_jobs=8, eval_method="cv", n_splits=3)
        extra.setdefault("_best", []).append(am.best_estimator); extra["best_estimators"] = list(set(extra["_best"]))
        return am.predict_proba(Xb)[:, 1]
    run("FLAML AutoML classifier @24 mo (60 s/fold)", f_flaml)

    # ---------------------------------------------------------------- TabNet at 24 months
    def f_tabnet(tr, te, extra):
        from pytorch_tabnet.tab_model import TabNetClassifier
        import torch; torch.manual_seed(SEED)
        pp, Xa, Xb, _ = prep(tr, te); m = ok24[tr]
        clf = TabNetClassifier(n_d=8, n_a=8, n_steps=3, seed=SEED, verbose=0)
        clf.fit(Xa[m].astype(np.float32), lab24[tr][m], max_epochs=100, patience=15, batch_size=64, virtual_batch_size=32)
        return clf.predict_proba(Xb.astype(np.float32))[:, 1]
    run("TabNet classifier @24 mo", f_tabnet)

    # ---------------------------------------------------------------- ADASYN + XGB at 24 months
    def f_adasyn(tr, te, extra):
        from imblearn.over_sampling import ADASYN
        from xgboost import XGBClassifier
        pp, Xa, Xb, _ = prep(tr, te); m = ok24[tr]
        try:
            Xr, yr = ADASYN(random_state=SEED, n_neighbors=5).fit_resample(Xa[m], lab24[tr][m])
        except ValueError:
            from imblearn.over_sampling import SMOTE
            Xr, yr = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(Xa[m], lab24[tr][m])
        clf = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_jobs=8, verbosity=0, random_state=SEED).fit(Xr, yr)
        return clf.predict_proba(Xb)[:, 1]
    run("ADASYN + XGB classifier @24 mo", f_adasyn)

    # ---------------------------------------------------------------- SDV synthetic augmentation
    def make_sdv(kind, n_mult=1.0, epochs=150):
        def f(tr, te, extra):
            from sdv.metadata import SingleTableMetadata
            from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer, TVAESynthesizer
            pp, Xa, Xb, names = prep(tr, te)
            cols = [f"f{i}" for i in range(len(names))]
            D = pd.DataFrame(Xa, columns=cols); D["time"] = t[tr]; D["event"] = e[tr]
            md = SingleTableMetadata(); md.detect_from_dataframe(D)
            syn = {"copula": lambda: GaussianCopulaSynthesizer(md), "ctgan": lambda: CTGANSynthesizer(md, epochs=epochs, verbose=False),
                   "tvae": lambda: TVAESynthesizer(md, epochs=epochs, verbose=False)}[kind]()
            syn.fit(D); S = syn.sample(int(n_mult * len(D)))
            S = S[(S["time"] >= 0)]; S["event"] = S["event"].round().clip(0, 1).astype(int)
            A = np.vstack([Xa, S[cols].values]); ta = np.concatenate([t[tr], S["time"].values]); ea = np.concatenate([e[tr], S["event"].values])
            return fit_rsf(A, ta, ea).predict(Xb)
        return f
    run("SDV GaussianCopula synthetic x1 appended -> RSF", make_sdv("copula"))
    run("SDV CTGAN synthetic x1 appended -> RSF", make_sdv("ctgan"))
    run("SDV TVAE synthetic x1 appended -> RSF", make_sdv("tvae"))

    # ---------------------------------------------------------------- ForestDiffusion
    def f_forestdiff(tr, te, extra):
        from ForestDiffusion import ForestDiffusionModel
        pp, Xa, Xb, names = prep(tr, te)
        D = np.hstack([Xa, t[tr][:, None], e[tr][:, None]]).astype(float)
        bin_idx = [i for i in range(Xa.shape[1]) if set(np.unique(Xa[:, i])) <= {0.0, 1.0}] + [D.shape[1] - 1]
        fd = ForestDiffusionModel(D, label_y=None, n_t=30, duplicate_K=50, bin_indexes=bin_idx, cat_indexes=[], int_indexes=[], diffusion_type="flow", n_jobs=1, seed=SEED)
        S = fd.generate(batch_size=len(D)); S = S[S[:, -2] >= 0]
        A = np.vstack([Xa, S[:, :-2]]); ta = np.concatenate([t[tr], S[:, -2]]); ea = np.concatenate([e[tr], np.clip(np.round(S[:, -1]), 0, 1)])
        return fit_rsf(A, ta, ea.astype(int)).predict(Xb)
    run("ForestDiffusion synthetic x1 appended -> RSF", f_forestdiff)

    # ---------------------------------------------------------------- Cleanlab
    def f_cleanlab(tr, te, extra):
        from cleanlab.filter import find_label_issues
        from sklearn.model_selection import cross_val_predict
        from xgboost import XGBClassifier
        pp, Xa, Xb, _ = prep(tr, te); m = ok24[tr]; idx = np.where(m)[0]
        probs = cross_val_predict(XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, n_jobs=8, verbosity=0, random_state=SEED), Xa[idx], lab24[tr][idx], cv=5, method="predict_proba")
        issues = find_label_issues(labels=lab24[tr][idx], pred_probs=probs, return_indices_ranked_by="self_confidence")
        drop = set(idx[issues]); extra.setdefault("_n", []).append(len(drop)); extra["mean_rows_flagged_per_fold"] = float(np.mean(extra["_n"]))
        keep = np.array([i for i in range(len(tr)) if i not in drop])
        return fit_rsf(Xa[keep], t[tr][keep], e[tr][keep]).predict(Xb)
    run("Cleanlab: drop flagged 24-mo label issues from training -> RSF", f_cleanlab)

    print("\n=== SUMMARY ===")
    for k, v in sorted(res.items(), key=lambda kv: -(kv[1].get("pooled_c", -1) if isinstance(kv[1], dict) else -1)):
        print(f"{k:62s} C={v.get('pooled_c', float('nan')):.3f}  AUC24={v.get('auc24_evaluable', float('nan')):.3f}" if "pooled_c" in v else f"{k:62s} {v.get('error')}")



if __name__ == "__main__":
    main()
