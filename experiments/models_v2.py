"""
models_v2 — uniform wrappers for every survival learner benchmarked in the v2 analysis.

Each wrapper exposes:
    fit(X, time, event)                 X: float ndarray
    predict_risk(X) -> ndarray          higher = higher hazard (used for C-index / AUC)
    predict_survival(X, times) -> (n, len(times)) survival probabilities (used for IBS / ECE / calibration)

Learners (name -> factory):
  tree/ensemble : RSF, ExtraSurvivalTrees, SurvivalTree, GBSA (tree boosting, Cox loss),
                  CWGB (componentwise boosting), XGB_Cox (XGBoost survival:cox), XGB_AFT
  linear        : Coxnet (elastic-net Cox)
  kernel        : SSVM_linear (FastSurvivalSVM, ranking), SSVM_rbf (FastKernelSurvivalSVM)
  neural        : DeepSurv (pycox CoxPH), DeepHit (DeepHitSingle), NnetSurvival (LogisticHazard),
                  MTLR (pycox MTLR), PCHazard
Survival functions for ranking-only models (SSVM, XGB_Cox) are obtained with a Breslow baseline
fitted on the training data (sksurv.linear_model.CoxPHSurvivalAnalysis style via BreslowEstimator).
"""
from __future__ import annotations
import warnings
import numpy as np
from sksurv.ensemble import (RandomSurvivalForest, ExtraSurvivalTrees, GradientBoostingSurvivalAnalysis,
                             ComponentwiseGradientBoostingSurvivalAnalysis)
from sksurv.tree import SurvivalTree
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.svm import FastSurvivalSVM, FastKernelSurvivalSVM
from sksurv.linear_model.coxph import BreslowEstimator
from sksurv.util import Surv
warnings.filterwarnings("ignore")
SEED = 42


def _surv_from_fns(fns, times):
    S = np.zeros((len(fns), len(times)))
    for i, fn in enumerate(fns):
        S[i] = np.interp(times, fn.x, fn.y, left=1.0, right=fn.y[-1])
    return S


class SksurvWrapper:
    """Models with predict_survival_function (RSF, ExtraTrees, SurvivalTree, GBSA, CWGB, Coxnet)."""
    def __init__(self, est, risk_sign=1.0):
        self.est, self.risk_sign = est, risk_sign

    def fit(self, X, time, event):
        self.est.fit(X, Surv.from_arrays(event=event.astype(bool), time=time))
        return self

    def predict_risk(self, X):
        return self.risk_sign * self.est.predict(X)

    def predict_survival(self, X, times):
        return _surv_from_fns(self.est.predict_survival_function(X, return_array=False), times)


class BreslowWrapper:
    """Ranking-only models: linear predictor -> Breslow baseline hazard for survival curves."""
    def __init__(self, est, kind):
        self.est, self.kind = est, kind

    def _lp(self, X):
        if self.kind == "svm":
            return self.est.predict(X)            # FastSurvivalSVM: higher = higher risk (rank_ratio=1)
        if self.kind == "xgb":
            return np.log(np.clip(self.est.predict(X, output_margin=False), 1e-12, None))  # cox: hazard ratio
        return self.est.predict(X)

    def fit(self, X, time, event):
        if self.kind == "xgb":
            import xgboost as xgb
            y = np.where(event.astype(bool), time, -time)   # survival:cox encoding
            d = xgb.DMatrix(X, label=y)
            self.est = xgb.train(self.params, d, num_boost_round=self.rounds)
            self._xgb = True
        else:
            # FastSurvivalSVM requires strictly positive times; a handful of patients are censored at 0 months
            self.est.fit(X, Surv.from_arrays(event=event.astype(bool), time=np.maximum(time, 0.05)))
        lp = self._lp_fit(X)
        self.breslow = BreslowEstimator().fit(lp, event.astype(bool), np.maximum(time, 0.05))
        return self

    def _lp_fit(self, X):
        return self._lp(X)

    def predict_risk(self, X):
        return self._lp(X)

    def predict_survival(self, X, times):
        fns = self.breslow.get_survival_function(self._lp(X))
        return _surv_from_fns(fns, times)


class XGBCox(BreslowWrapper):
    def __init__(self, rounds=300, **params):
        self.params = dict(objective="survival:cox", eta=0.05, max_depth=3, subsample=0.8,
                           colsample_bytree=0.8, min_child_weight=5, seed=SEED, verbosity=0)
        self.params.update(params); self.rounds = rounds; self.kind = "xgb"; self.est = None

    def _lp(self, X):
        import xgboost as xgb
        return np.log(np.clip(self.est.predict(xgb.DMatrix(X)), 1e-12, None))


class XGBAFT:
    """XGBoost accelerated failure time; survival via normal AFT distribution on log-time."""
    def __init__(self, rounds=300, sigma=1.0):
        self.rounds, self.sigma = rounds, sigma

    def fit(self, X, time, event):
        import xgboost as xgb
        lb = np.asarray(time, float); ub = np.where(event.astype(bool), time, np.inf)
        d = xgb.DMatrix(X); d.set_float_info("label_lower_bound", lb); d.set_float_info("label_upper_bound", ub)
        self.params = dict(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=self.sigma,
                           eta=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, seed=SEED, verbosity=0)
        self.est = xgb.train(self.params, d, num_boost_round=self.rounds)
        return self

    def _mu(self, X):
        import xgboost as xgb
        return np.log(np.clip(self.est.predict(xgb.DMatrix(X)), 1e-6, None))  # predicted median time -> log

    def predict_risk(self, X):
        return -self._mu(X)

    def predict_survival(self, X, times):
        from scipy.stats import norm
        mu = self._mu(X)[:, None]
        return 1.0 - norm.cdf((np.log(np.clip(times, 1e-6, None))[None, :] - mu) / self.sigma)


class PycoxWrapper:
    """pycox models: CoxPH (DeepSurv), DeepHitSingle, LogisticHazard (nnet-survival), MTLR, PCHazard."""
    def __init__(self, kind="DeepSurv", num_durations=20, hidden=(32, 32), dropout=0.3, lr=1e-3,
                 epochs=200, batch=64, patience=15, weight_decay=1e-4, seed=SEED):
        self.kind, self.num_durations, self.hidden, self.dropout = kind, num_durations, hidden, dropout
        self.lr, self.epochs, self.batch, self.patience, self.wd, self.seed = lr, epochs, batch, patience, weight_decay, seed

    def _build(self, in_features, out_features):
        import torch, torchtuples as tt
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        return tt.practical.MLPVanilla(in_features, list(self.hidden), out_features, batch_norm=True,
                                       dropout=self.dropout, output_bias=(self.kind != "DeepSurv"))

    def fit(self, X, time, event):
        import torch, torchtuples as tt
        from pycox.models import CoxPH, DeepHitSingle, LogisticHazard, MTLR, PCHazard
        from sklearn.model_selection import train_test_split
        X = X.astype("float32"); t = np.asarray(time, "float32"); e = np.asarray(event, "float32")
        Xtr, Xva, ttr, tva, etr, eva = train_test_split(X, t, e, test_size=0.2, random_state=self.seed, stratify=e)
        if self.kind == "DeepSurv":
            net = self._build(X.shape[1], 1)
            self.model = CoxPH(net, tt.optim.Adam(lr=self.lr, weight_decay=self.wd))
            ytr, yva = (ttr, etr), (tva, eva)
        else:
            cls = {"DeepHit": DeepHitSingle, "NnetSurvival": LogisticHazard, "MTLR": MTLR, "PCHazard": PCHazard}[self.kind]
            self.labtrans = cls.label_transform(self.num_durations)
            ytr = self.labtrans.fit_transform(ttr, etr); yva = self.labtrans.transform(tva, eva)
            net = self._build(X.shape[1], self.labtrans.out_features)
            kw = dict(alpha=0.2, sigma=0.1) if self.kind == "DeepHit" else {}
            self.model = cls(net, tt.optim.Adam(lr=self.lr, weight_decay=self.wd), duration_index=self.labtrans.cuts, **kw)
        cb = [tt.callbacks.EarlyStopping(patience=self.patience)]
        self.model.fit(Xtr, ytr, self.batch, self.epochs, cb, verbose=False, val_data=(Xva, yva))
        if self.kind == "DeepSurv":
            self.model.compute_baseline_hazards(Xtr, ytr)
        return self

    def _surv_df(self, X):
        X = X.astype("float32")
        if self.kind == "PCHazard":
            return self.model.predict_surv_df(X)
        if self.kind == "DeepSurv":
            return self.model.predict_surv_df(X)
        return self.model.interpolate(10).predict_surv_df(X) if self.kind in ("DeepHit", "NnetSurvival", "MTLR") else self.model.predict_surv_df(X)

    def predict_survival(self, X, times):
        sdf = self._surv_df(X)
        grid = sdf.index.values.astype(float); S = sdf.values.T  # (n, grid)
        out = np.zeros((S.shape[0], len(times)))
        for i in range(S.shape[0]):
            out[i] = np.interp(times, grid, S[i], left=1.0, right=S[i][-1])
        return out

    def predict_risk(self, X):
        if self.kind == "DeepSurv":
            return self.model.predict(X.astype("float32")).ravel()
        # risk = 1 - mean survival over the grid (expected survival proxy); negative for ranking
        sdf = self._surv_df(X)
        return -np.trapz(sdf.values.T, sdf.index.values.astype(float), axis=1)


def rsf_factory(**kw):
    p = dict(n_estimators=200, min_samples_split=4, min_samples_leaf=12, max_features="sqrt", n_jobs=-1, random_state=SEED); p.update(kw)
    return SksurvWrapper(RandomSurvivalForest(**p))


MODEL_FACTORIES = {
    "RSF": lambda: rsf_factory(),
    "ExtraSurvivalTrees": lambda: SksurvWrapper(ExtraSurvivalTrees(n_estimators=300, min_samples_split=4, min_samples_leaf=12,
                                                                    max_features="sqrt", n_jobs=-1, random_state=SEED)),
    "SurvivalTree": lambda: SksurvWrapper(SurvivalTree(min_samples_split=20, min_samples_leaf=15, max_depth=4, random_state=SEED)),
    "GBSA": lambda: SksurvWrapper(GradientBoostingSurvivalAnalysis(n_estimators=300, learning_rate=0.05, max_depth=3,
                                                                    subsample=0.8, random_state=SEED)),
    "CWGB": lambda: SksurvWrapper(ComponentwiseGradientBoostingSurvivalAnalysis(n_estimators=300, learning_rate=0.1, random_state=SEED)),
    "Coxnet": lambda: SksurvWrapper(CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=20, fit_baseline_model=True)),
    "XGB_Cox": lambda: XGBCox(),
    "XGB_AFT": lambda: XGBAFT(),
    "SSVM_linear": lambda: BreslowWrapper(FastSurvivalSVM(alpha=1.0, rank_ratio=1.0, max_iter=200, random_state=SEED), "svm"),
    "SSVM_rbf": lambda: BreslowWrapper(FastKernelSurvivalSVM(kernel="rbf", alpha=1.0, rank_ratio=1.0, max_iter=100, random_state=SEED), "svm"),
    "DeepSurv": lambda: PycoxWrapper("DeepSurv"),
    "DeepHit": lambda: PycoxWrapper("DeepHit"),
    "NnetSurvival": lambda: PycoxWrapper("NnetSurvival"),
    "MTLR": lambda: PycoxWrapper("MTLR"),
    "PCHazard": lambda: PycoxWrapper("PCHazard"),
}

if __name__ == "__main__":
    # smoke test on one fold
    import time as _t
    from pathlib import Path; import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from pipeline_v2 import load_cohort, encode, Preprocessor, EVENT_COL
    from sklearn.model_selection import StratifiedKFold
    from sksurv.metrics import concordance_index_censored
    df, _ = load_cohort(); X = encode(df); t = df["time_surv"].values; e = df[EVENT_COL].values.astype(bool)
    tr, te = next(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, e))
    pp = Preprocessor().fit(X.iloc[tr]); Xtr, Xte = pp.transform(X.iloc[tr]), pp.transform(X.iloc[te])
    for name, f in MODEL_FACTORIES.items():
        t0 = _t.time()
        try:
            m = f().fit(Xtr, t[tr], e[tr]); r = m.predict_risk(Xte); S = m.predict_survival(Xte, np.array([12., 24., 36.]))
            print(f"{name:20s} C={concordance_index_censored(e[te], t[te], r)[0]:.3f}  S12 mean={S[:,0].mean():.2f}  ({_t.time()-t0:.1f}s)")
        except Exception as ex:
            print(f"{name:20s} FAILED: {type(ex).__name__}: {ex}")
