"""Four public censored cohorts, as distributed with scikit-survival (GPL-3.0 code; datasets cited below). Downloaded
from its GitHub repository into data/; not committed.
  flchain  Mayo Clinic general population aged 50+, serum free light chains; death (Dispenzieri et al., 2012)
  gbsg2    German Breast Cancer Study Group 2; recurrence-free survival (Schumacher et al., 1994)
  whas500  Worcester Heart Attack Study; death after myocardial infarction (Hosmer et al., 2008)
  actg320  AIDS Clinical Trials Group 320; AIDS-defining event or death (Hosmer et al., 2008)"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.io import arff

REPO = "https://github.com/sebp/scikit-survival.git"
# name: (file, time column, event column, event value, columns that must never be features)
SPEC = {
    "flchain": ("flchain", "futime", "death", "dead", ["chapter", "sample.yr", "flc.grp"]),
    "gbsg2": ("GBSG2", "time", "cens", "1", []),
    "whas500": ("whas500", "lenfol", "fstat", "1", []),
    "actg320": ("actg320", "time", "censor", "1", ["time_d", "censor_d", "txgrp"]),
}
LEAK = {"flchain": "chapter"}   # cause of death: recorded only for people who died


def fetch(root: str = "data") -> Path:
    p = Path(root) / "scikit-survival"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, str(p)], check=True)
    return p / "sksurv" / "datasets" / "data"


def load(name: str, root: str = "data", with_leak: bool = False) -> Dict:
    f, tcol, ecol, ev, drop = SPEC[name]
    raw, _ = arff.loadarff(fetch(root) / f"{f}.arff")
    df = pd.DataFrame(raw)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.decode("utf-8").replace("?", np.nan)
    time = pd.to_numeric(df[tcol]).values.astype(float)
    event = (df[ecol].astype(str) == ev).values
    leak = df[LEAK[name]].notna().astype(float).rename("leak_cause_recorded") if with_leak and name in LEAK else None
    X = df.drop(columns=[tcol, ecol] + drop)
    X = pd.get_dummies(X, drop_first=True, dtype=float)
    if leak is not None:
        X = pd.concat([X, leak], axis=1)
    ok = time > 0
    return {"X": X[ok].reset_index(drop=True), "time": time[ok], "event": event[ok]}
