import numpy as np
import pandas as pd
import pytest


def test_deepsurv_ranks_a_simple_hazard():
    pytest.importorskip("torch")
    from survbench.metrics import harrell
    from survbench.models import DeepSurv
    rng = np.random.default_rng(0); n = 600
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    t = rng.exponential(1 / np.exp(X.a.values)); c = rng.exponential(2, n)
    e = t <= c; t = np.minimum(t, c)
    m = DeepSurv(epochs=150, lr=1e-2).fit(X, t, e)
    assert harrell(t, e, m.risk(X)) > 0.65
    S = m.survival(X.iloc[:5], np.array([0.1, 0.5, 1.0]))
    assert S.shape == (5, 3) and (np.diff(S, axis=1) <= 1e-9).all()
