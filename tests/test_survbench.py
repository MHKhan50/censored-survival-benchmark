import numpy as np
import pandas as pd

from survbench.metrics import harrell, ibs, km, uno
from survbench.models import Cox, DiscreteTimeGBM


def sim(n=600, seed=0):
    r = np.random.default_rng(seed); x = r.normal(size=(n, 2))
    T = r.exponential(1 / np.exp(0.8 * x[:, 0])); C = r.exponential(2, n)
    return pd.DataFrame(x, columns=["a", "b"]), np.minimum(T, C), T <= C


def test_km_simple():
    ut, s = km(np.array([1., 2, 3, 4]), np.array([True, False, True, True]))
    assert np.allclose(s, [0.75, 0.75, 0.375, 0.0])


def test_concordance_extremes():
    t = np.array([1., 2, 3]); e = np.array([True, True, False])
    assert harrell(t, e, np.array([3., 2, 1])) == 1 and harrell(t, e, np.array([1., 2, 3])) == 0
    assert uno(t, e, np.array([3., 2, 1]), t, e, tau=10) == 1


def test_cox_recovers_the_coefficient():
    X, t, e = sim(3000)
    b = Cox(l2=0).fit(X, t, e).b / X.std(ddof=0).values   # back to the original scale
    assert abs(b[0] - 0.8) < 0.1 and abs(b[1]) < 0.1


def test_models_beat_km_on_brier():
    X, t, e = sim(); tr, te = np.arange(400), np.arange(400, 600)
    grid = np.quantile(t[tr][e[tr]], np.linspace(.1, .8, 5))
    ku, ks = km(t[tr], e[tr])
    from survbench.metrics import step
    base = ibs(t[te], e[te], np.repeat(step(ku, ks, grid, left=False)[None], 200, 0), grid, t[tr], e[tr])[0]
    for M in (Cox, DiscreteTimeGBM):
        m = M().fit(X.iloc[tr], t[tr], e[tr])
        assert ibs(t[te], e[te], m.survival(X.iloc[te], grid), grid, t[tr], e[tr])[0] < base
        assert harrell(t[te], e[te], m.risk(X.iloc[te])) > 0.6   # true model about 0.70
