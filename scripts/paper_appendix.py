"""Print the LaTeX rows of the paper's appendix tables from the result files."""
import json
from collections import Counter

import sys; sys.path.insert(0, "scripts")
from paper_data import load, ORDER
tuned, default = load()
deep = tuned

print("% Table A1: default vs tuned, Uno's C")
for k, n in ORDER:
    cells = [f"{default[k][m]['uno']['mean']:.3f} / {tuned[k][m]['uno']['mean']:.3f}" for m in ("cox", "dt_gbm", "rsf")]
    print(f"{n} & " + " & ".join(cells) + r" \\")

print("% Table A2: tuned, Harrell's C")
for k, n in ORDER:
    cells = [f"{tuned[k][m]['harrell']['mean']:.3f}" for m in ("cox", "dt_gbm", "rsf")]
    cells.append(f"{deep[k]['deepsurv']['harrell']['mean']:.3f}")
    cells.append(f"{tuned[k]['naive_gbm']['harrell']['mean']:.3f}")
    print(f"{n} & " + " & ".join(cells) + r" \\")

def top(params):
    c = Counter(json.dumps(p, sort_keys=True) for p in params)
    p, k = c.most_common(1)[0]
    return json.loads(p), k

print("% Table A3: most often chosen settings (count of 20)")
for k, n in ORDER:
    cp = tuned[k]["chosen_params"]; dp = deep[k]["chosen_params"]["deepsurv"]
    l2 = Counter(p["l2"] for p in cp["cox"])[1.0]
    g, gk = top(cp["dt_gbm"]); r, rk = top(cp["rsf"]); d, dk = top(dp)
    print(f"{n} & {l2} & {g['learning_rate']}, {g['max_leaf_nodes']} ({gk}) & {r['min_samples_leaf']}, {r['max_features']} ({rk}) "
          f"& {d['hidden']}, {d['dropout']}, {d['lr']:g} ({dk}) \\\\")
