"""Three survival models that return S(t | x) on a time grid and a risk score.
  cox       Cox proportional hazards, Breslow ties, small L2 penalty, Breslow baseline hazard
  dt_gbm    discrete-time survival: person-period rows on 10 event-time intervals, gradient boosting for the hazard
  naive_gbm gradient boosting classifier of "event observed" that ignores follow-up time (a common mistake)
Preprocessing (median imputation with missing indicators, scaling) is fitted on training rows only."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def prep():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())


class Cox:
    def __init__(self, l2: float = 1e-2):
        self.l2 = l2

    def fit(self, X, t, e):
        self.p = prep().fit(X); Z = self.p.transform(X)
        o = np.argsort(-t); Z, t, e = Z[o], t[o], e[o].astype(float)

        def f(b):
            eta = Z @ b; m = eta.max(); w = np.exp(eta - m)
            cw = np.cumsum(w); cwz = np.cumsum(w[:, None] * Z, 0)
            # Breslow: the risk set of a death at time t is everyone with time >= t (sorted descending, ties last).
            last = np.searchsorted(-t, -t, side="right") - 1
            ll = (e * (eta - m - np.log(cw[last]))).sum() - self.l2 * b @ b
            g = (e[:, None] * (Z - cwz[last] / cw[last][:, None])).sum(0) - 2 * self.l2 * b
            return -ll, -g
        self.b = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
        eta = Z @ self.b
        ut = np.unique(t[e == 1])
        risk = np.array([np.exp(eta[t >= u]).sum() for u in ut])
        d = np.array([((t == u) & (e == 1)).sum() for u in ut])
        self.ut, self.H0 = ut, np.cumsum(d / risk)
        return self

    def risk(self, X):
        return self.p.transform(X) @ self.b

    def survival(self, X, grid):
        H = np.interp(grid, self.ut, self.H0, left=0.0)
        return np.exp(-np.outer(np.exp(self.risk(X)), H))


class DiscreteTimeGBM:
    def __init__(self, k: int = 10, seed: int = 0, learning_rate: float = 0.05, max_leaf_nodes: int = 15):
        self.k, self.seed, self.lr, self.leaves = k, seed, learning_rate, max_leaf_nodes

    def fit(self, X, t, e):
        self.p = prep().fit(X); Z = self.p.transform(X)
        self.cuts = np.unique(np.quantile(t[e == 1], np.linspace(0, 1, self.k + 1)[1:-1]))
        j = np.searchsorted(self.cuts, t, side="left")
        rows, ys, js = [], [], []
        for i in range(len(t)):
            for k in range(j[i] + 1):
                rows.append(i); js.append(k); ys.append(int(e[i] and k == j[i]))
        A = np.c_[Z[rows], js]
        self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=self.lr, max_leaf_nodes=self.leaves,
                                                l2_regularization=1.0, random_state=self.seed).fit(A, ys)
        return self

    def _hazards(self, X):
        Z = self.p.transform(X); K = len(self.cuts) + 1
        return np.stack([self.m.predict_proba(np.c_[Z, np.full(len(Z), k)])[:, 1] for k in range(K)], 1)

    def survival(self, X, grid):
        S = np.cumprod(1 - self._hazards(X), 1)
        idx = np.searchsorted(self.cuts, grid, side="left")
        # S(t) is the survival at the end of interval idx-1 (before the interval that contains t)
        S0 = np.c_[np.ones(len(S)), S]
        return S0[:, idx]

    def risk(self, X):
        return -np.cumprod(1 - self._hazards(X), 1)[:, -1]


class NaiveGBM:
    """Predicts 'event observed' with no regard to time; censored people count as survivors."""
    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, X, t, e):
        self.p = prep().fit(X)
        self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                l2_regularization=1.0, random_state=self.seed).fit(self.p.transform(X), e)
        return self

    def risk(self, X):
        return self.m.predict_proba(self.p.transform(X))[:, 1]

    def survival(self, X, grid):
        return np.repeat(1 - self.risk(X)[:, None], len(grid), 1)


class RSF:
    """Random survival forest (Ishwaran et al., 2008) from scikit-survival; optional dependency
    (pip install scikit-survival). Survival curves are read off the forest's event-time grid."""
    def __init__(self, seed: int = 0, min_samples_leaf: int = 15, max_features="sqrt"):
        self.seed, self.leaf, self.mf = seed, min_samples_leaf, max_features

    def fit(self, X, t, e):
        from sksurv.ensemble import RandomSurvivalForest
        from sksurv.util import Surv
        self.p = prep().fit(X)
        self.m = RandomSurvivalForest(n_estimators=300, min_samples_leaf=self.leaf, max_features=self.mf, n_jobs=-1,
                                      random_state=self.seed).fit(self.p.transform(X), Surv.from_arrays(e.astype(bool), t))
        return self

    def risk(self, X):
        return self.m.predict(self.p.transform(X))

    def survival(self, X, grid):
        S = self.m.predict_survival_function(self.p.transform(X), return_array=True)
        ut = self.m.unique_times_
        idx = np.searchsorted(ut, grid, side="right") - 1
        S0 = np.c_[np.ones(len(S)), S]
        return S0[:, idx + 1]


class DeepSurv:
    """DeepSurv (Katzman et al., 2018): a small neural network trained with the Cox partial likelihood (Breslow
    ties), full-batch Adam with weight decay; survival from the Breslow baseline hazard of the network's risk.
    Optional dependency (PyTorch)."""
    def __init__(self, seed: int = 0, hidden: int = 64, dropout: float = 0.2, epochs: int = 300, lr: float = 1e-3,
                 weight_decay: float = 1e-4):
        self.seed, self.hidden, self.dropout, self.epochs, self.lr, self.wd = seed, hidden, dropout, epochs, lr, weight_decay

    def fit(self, X, t, e):
        import torch
        torch.manual_seed(self.seed)
        self.p = prep().fit(X); Z = torch.tensor(self.p.transform(X), dtype=torch.float32)
        o = np.argsort(-t); Zs = Z[o]; es = torch.tensor(e[o].astype(np.float32))
        ts = t[o]; last = torch.tensor(np.searchsorted(-ts, -ts, side="right") - 1)
        h = self.hidden
        self.net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout),
                                       torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Dropout(self.dropout),
                                       torch.nn.Linear(h, 1))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        n_ev = max(float(es.sum()), 1.0)
        for _ in range(self.epochs):
            self.net.train(); opt.zero_grad()
            eta = self.net(Zs).squeeze(1)
            lse = torch.logcumsumexp(eta, 0)[last]           # log of the risk-set sum, Breslow ties
            loss = -((eta - lse) * es).sum() / n_ev
            loss.backward(); opt.step()
        eta = self.risk(X)
        ut = np.unique(t[e == 1])
        w = np.exp(eta - eta.max())
        risk = np.array([w[t >= u].sum() for u in ut]) * np.exp(eta.max())
        d = np.array([((t == u) & (e == 1)).sum() for u in ut])
        self.ut, self.H0 = ut, np.cumsum(d / risk)
        return self

    def risk(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(self.p.transform(X), dtype=torch.float32)).squeeze(1).numpy().astype(float)

    def survival(self, X, grid):
        H = np.interp(grid, self.ut, self.H0, left=0.0)
        return np.exp(-np.outer(np.exp(np.clip(self.risk(X), -30, 30)), H))
