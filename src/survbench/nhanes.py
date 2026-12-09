"""A fifth, large cohort: NHANES 1999-2010 adults linked to the NCHS public-use Linked Mortality File (follow-up to
31 December 2019). Outcome: all-cause death; time: months from the examination, in years. Features: age, sex,
race/ethnicity and nine routine blood measures (the PhenoAge panel). Files are downloaded from CDC/NCHS into
data/nhanes/; nothing is bundled. NHANES is public-domain US government data.

Adults aged 20-79, eligible for linkage, with every blood measure. NHANES top-codes age at 85 in 1999-2006 and at 80
in 2007-2010, so ages of 80 and over are not comparable across cycles and are excluded."""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

CYCLES = {
    1999: ("DEMO", "LAB18", "LAB25", "LAB11"),
    2001: ("DEMO_B", "L40_B", "L25_B", "L11_B"),
    2003: ("DEMO_C", "L40_C", "L25_C", "L11_C"),
    2005: ("DEMO_D", "BIOPRO_D", "CBC_D", "CRP_D"),
    2007: ("DEMO_E", "BIOPRO_E", "CBC_E", "CRP_E"),
    2009: ("DEMO_F", "BIOPRO_F", "CBC_F", "CRP_F"),
}
XPT_URLS = ["https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{y}/DataFiles/{f}.xpt",
            "https://wwwn.cdc.gov/Nchs/Nhanes/{y}-{y1}/{f}.XPT"]
MORT_URL = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
            "NHANES_{y}_{y1}_MORT_2019_PUBLIC.dat")
RENAME = {"LBDSCR": "LBXSCR", "LBDSAPSI": "LBXSAPSI"}   # 2001-2002 names two variables differently
LABS = {"LBXSAL": "albumin", "LBXSCR": "creatinine", "LBXSGL": "glucose", "LBXSAPSI": "alk_phosphatase",
        "LBXLYPCT": "lymphocyte_pct", "LBXMCVSI": "mcv", "LBXRDW": "rdw", "LBXWBCSI": "wbc", "LBXCRP": "crp"}


def _get(urls: List[str], dest: Path) -> None:
    last = None
    for attempt in range(5):
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "cox-vs-ml-survival-evaluation"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if data[:6] == b"<!DOCT" or data[:5] == b"<html":
                    raise ValueError("HTML page instead of data")
                dest.write_bytes(data)
                return
            except Exception as ex:
                last = ex
                print(f"download attempt {attempt + 1} failed for {dest.name}: {ex}", flush=True)
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"could not download {dest.name}: {last}")


def read_mortality(path) -> pd.DataFrame:
    """Fixed-width LMF: SEQN 1-6, ELIGSTAT 15, MORTSTAT 16, PERMTH_EXM 46-48 (1-based columns)."""
    d = pd.read_fwf(path, colspecs=[(0, 6), (14, 15), (15, 16), (45, 48)],
                    names=["SEQN", "ELIGSTAT", "MORTSTAT", "PERMTH_EXM"], dtype=str)
    return d.apply(lambda c: pd.to_numeric(c.str.strip(), errors="coerce"))


def frame(root: str = "data") -> pd.DataFrame:
    raw = Path(root) / "nhanes"; raw.mkdir(parents=True, exist_ok=True)
    out = []
    for y, files in CYCLES.items():
        for f in files:
            if not (raw / f"{f}.xpt").exists():
                _get([u.format(y=y, y1=y + 1, f=f) for u in XPT_URLS], raw / f"{f}.xpt")
        mf = raw / f"NHANES_{y}_{y + 1}_MORT_2019_PUBLIC.dat"
        if not mf.exists():
            _get([MORT_URL.format(y=y, y1=y + 1)], mf)
        d = pd.read_sas(raw / f"{files[0]}.xpt", format="xport")[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1"]]
        for f in files[1:]:
            lab = pd.read_sas(raw / f"{f}.xpt", format="xport")
            lab = lab.rename(columns={k: v for k, v in RENAME.items() if k in lab and v not in lab})
            keep = ["SEQN"] + [c for c in LABS if c in lab and c not in d]
            d = d.merge(lab[keep], on="SEQN", how="left", validate="one_to_one")
        out.append(d.merge(read_mortality(mf), on="SEQN", how="left", validate="one_to_one"))
        print(f"NHANES {y}-{y + 1}: ok", flush=True)
    return pd.concat(out, ignore_index=True)


def select(df: pd.DataFrame) -> Dict:
    d = df[(df.RIDAGEYR >= 20) & (df.RIDAGEYR <= 79) & (df.ELIGSTAT == 1) & (df.PERMTH_EXM > 0)]
    d = d.dropna(subset=list(LABS) + ["MORTSTAT"])
    X = d[list(LABS)].rename(columns=LABS).astype(float)
    X["crp"] = np.log(X["crp"] + 0.01)
    X.insert(0, "age", d.RIDAGEYR.astype(float).values)
    X.insert(1, "female", (d.RIAGENDR == 2).astype(float).values)
    race = pd.get_dummies(d.RIDRETH1.astype(int).map({1: "mexican_american", 2: "other_hispanic", 3: "white",
                                                      4: "black", 5: "other"}), prefix="race", dtype=float)
    X = pd.concat([X.reset_index(drop=True), race.drop(columns=["race_white"], errors="ignore").reset_index(drop=True)], axis=1)
    return {"X": X, "time": d.PERMTH_EXM.values.astype(float) / 12.0, "event": (d.MORTSTAT == 1).values}


def load(root: str = "data") -> Dict:
    return select(frame(root))
