"""Repeated 70/30 splits (stratified by event) on each cohort. For each split: Cox, discrete-time GBM, naive GBM and
Kaplan-Meier (no covariates). Metrics: Harrell's C, Uno's C (tau = 80th percentile of training times), IPCW
integrated Brier score over 10 times between the 10th and 80th percentiles of training event times.
Extra: on flchain, a post-outcome variable (cause of death recorded) is added to show what leakage looks like."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from . import data as D
from . import nhanes as N
from .metrics import harrell, ibs, km, step, uno
from .models import RSF, Cox, DeepSurv, DiscreteTimeGBM, NaiveGBM

MODELS = {"cox": Cox, "dt_gbm": DiscreteTimeGBM, "naive_gbm": NaiveGBM}
GRIDS = {"cox": [{"l2": v} for v in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6)],
         "dt_gbm": [{"learning_rate": lr, "max_leaf_nodes": l} for lr in (0.03, 0.1) for l in (7, 15, 31)],
         "rsf": [{"min_samples_leaf": l, "max_features": f} for l in (5, 15, 30) for f in ("sqrt", 0.5)],
         "deepsurv": [{"hidden": h, "dropout": d, "lr": lr} for h in (32, 128) for d in (0.1, 0.4) for lr in (1e-3, 1e-2)]}


def tuned(name, M, X, t, e, seed):
    """Pick hyperparameters by Uno's C in 3-fold cross-validation inside the training part only."""
    from sklearn.model_selection import StratifiedKFold
    grid = GRIDS.get(name)
    if not grid:
        return M(), None
    best, best_c = None, -1
    for params in grid:
        cs = []
        for i, j in StratifiedKFold(3, shuffle=True, random_state=seed).split(X, e):
            m = M(**params).fit(X.iloc[i], t[i], e[i])
            cs.append(uno(t[j], e[j], m.risk(X.iloc[j]), t[i], e[i], np.quantile(t[i], 0.8)))
        if np.mean(cs) > best_c:
            best, best_c = params, float(np.mean(cs))
    return M(**best), best


def one_split(ds, seed, models=MODELS, tune=False):
    X, t, e = ds["X"], ds["time"], ds["event"]
    tr, te = train_test_split(np.arange(len(t)), test_size=0.3, random_state=seed, stratify=e)
    tau = np.quantile(t[tr], 0.8)
    grid = np.quantile(t[tr][e[tr]], np.linspace(0.1, 0.8, 10))
    out = {}
    ku, ks = km(t[tr], e[tr])
    S_km = np.repeat(step(ku, ks, grid, left=False)[None, :], len(te), 0)
    out["kaplan_meier"] = {"ibs": ibs(t[te], e[te], S_km, grid, t[tr], e[tr])[0], "harrell": 0.5, "uno": 0.5}
    for name, M in models.items():
        if tune:
            m, chosen = tuned(name, M, X.iloc[tr].reset_index(drop=True), t[tr], e[tr], seed)
        else:
            m, chosen = M(), None
        m = m.fit(X.iloc[tr], t[tr], e[tr])
        r = m.risk(X.iloc[te]); S = m.survival(X.iloc[te], grid)
        out[name] = {"harrell": harrell(t[te], e[te], r), "uno": uno(t[te], e[te], r, t[tr], e[tr], tau),
                     "ibs": ibs(t[te], e[te], S, grid, t[tr], e[tr])[0], "params": chosen}
    return out


def summarise(splits):
    names = splits[0].keys(); res = {}
    for n in names:
        res[n] = {k: {"mean": float(np.mean([s[n][k] for s in splits])),
                      "lo": float(np.quantile([s[n][k] for s in splits], .025)),
                      "hi": float(np.quantile([s[n][k] for s in splits], .975))} for k in ("harrell", "uno", "ibs")}
    for other in ("deepsurv",):
        if other in splits[0]:
            dd = np.array([s[other]["uno"] - s["cox"]["uno"] for s in splits])
            ddb = np.array([s[other]["ibs"] - s["cox"]["ibs"] for s in splits])
            res[f"{other}_minus_cox"] = {"uno_mean": float(dd.mean()), "uno_min": float(dd.min()), "uno_max": float(dd.max()),
                                         "splits_better_uno": int((dd > 0).sum()), "ibs_mean": float(ddb.mean()),
                                         "splits_better_ibs": int((ddb < 0).sum()), "n_splits": len(splits)}
    if "rsf" in splits[0]:
        dr = np.array([s["rsf"]["uno"] - s["cox"]["uno"] for s in splits])
        dbr = np.array([s["rsf"]["ibs"] - s["cox"]["ibs"] for s in splits])
        res["rsf_minus_cox"] = {"uno_mean": float(dr.mean()), "uno_min": float(dr.min()), "uno_max": float(dr.max()),
                                "splits_rsf_better_uno": int((dr > 0).sum()), "ibs_mean": float(dbr.mean()),
                                "splits_rsf_better_ibs": int((dbr < 0).sum()), "n_splits": len(splits)}
    d = np.array([s["dt_gbm"]["uno"] - s["cox"]["uno"] for s in splits])
    db = np.array([s["dt_gbm"]["ibs"] - s["cox"]["ibs"] for s in splits])
    res["dt_gbm_minus_cox"] = {"uno_mean": float(d.mean()), "uno_min": float(d.min()), "uno_max": float(d.max()),
                               "splits_gbm_better_uno": int((d > 0).sum()), "ibs_mean": float(db.mean()),
                               "splits_gbm_better_ibs": int((db < 0).sum()), "n_splits": len(splits)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--with-rsf", action="store_true", help="add a random survival forest (needs scikit-survival)")
    ap.add_argument("--tune", action="store_true", help="choose hyperparameters by inner 3-fold cross-validation")
    ap.add_argument("--with-deepsurv", action="store_true", help="add DeepSurv (needs PyTorch)")
    ap.add_argument("--cohorts", default=",".join(D.SPEC), help="comma-separated; the four defaults and/or nhanes")
    a = ap.parse_args(argv); res = {}
    cohorts = a.cohorts.split(",")
    if a.with_rsf:
        MODELS["rsf"] = RSF
    if a.with_deepsurv:
        MODELS["deepsurv"] = DeepSurv
    for name in cohorts:
        ds = N.load(a.data) if name == "nhanes" else D.load(name, a.data)
        info = {"n": int(len(ds["time"])), "events": int(ds["event"].sum()), "features": int(ds["X"].shape[1])}
        splits = [one_split(ds, s, tune=a.tune) for s in range(a.repeats)]
        res[name] = {"data": info, **summarise(splits),
                     "chosen_params": {m: [s[m].get("params") for s in splits] for m in splits[0] if "params" in splits[0][m]}}
        print(name, json.dumps(info), {k: round(v["uno"]["mean"], 3) for k, v in res[name].items() if "uno" in v},
              {k: round(v["ibs"]["mean"], 4) for k, v in res[name].items() if "ibs" in v}, flush=True)
    if "flchain" in cohorts:
        leak = D.load("flchain", a.data, with_leak=True)
        res["flchain_with_leak"] = summarise([one_split(leak, s, {"cox": Cox, "dt_gbm": DiscreteTimeGBM}) for s in range(3)])
        print("leak", {k: round(v["uno"]["mean"], 3) for k, v in res["flchain_with_leak"].items() if "uno" in v}, flush=True)
    name = "summary_tuned" if a.tune else "summary_rsf" if a.with_rsf else "summary"
    if a.with_deepsurv:
        name += "_deepsurv"
    if cohorts != list(D.SPEC):
        name += "_" + "_".join(cohorts)
    Path(a.out).mkdir(exist_ok=True); Path(a.out, name + ".json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
