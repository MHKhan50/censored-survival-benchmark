import numpy as np
import pandas as pd

from survbench.nhanes import LABS, read_mortality, select


def test_read_mortality_fixed_width(tmp_path):
    line = "000123" + " " * 8 + "1" + "1" + "001" + " " * 23 + "200" + "150"
    p = tmp_path / "m.dat"; p.write_text(line + "\n")
    m = read_mortality(p)
    assert m.iloc[0].tolist() == [123, 1, 1, 150]


def test_select_filters_and_builds_features():
    base = {"SEQN": [1, 2, 3, 4], "RIDAGEYR": [45, 19, 85, 60], "RIAGENDR": [2, 1, 1, 1], "RIDRETH1": [3, 4, 4, 1],
            "ELIGSTAT": [1, 1, 1, 1], "MORTSTAT": [1, 0, 0, 0], "PERMTH_EXM": [120, 60, 60, 24]}
    base.update({k: [1.0, 1.0, 1.0, 1.0] for k in LABS})
    ds = select(pd.DataFrame(base))
    assert len(ds["time"]) == 2 and ds["event"].tolist() == [True, False]
    assert np.allclose(ds["time"], [10.0, 2.0]) and ds["X"]["female"].tolist() == [1.0, 0.0]
    assert "race_white" not in ds["X"] and ds["X"].shape[1] == 2 + len(LABS) + 1
