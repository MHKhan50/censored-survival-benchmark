"""Print the LaTeX rows of the paper's appendix tables from the result files."""
import json
from collections import Counter

R = "results/"
default = json.load(open(R + "summary_rsf.json"))
default["nhanes"] = json.load(open(R + "kaggle-nhanes/summary_rsf_nhanes.json"))["nhanes"]
tuned = json.load(open(R + "summary_tuned.json"))
tuned["nhanes"] = json.load(open(R + "kaggle-nhanes-tuned20/summary_tuned_nhanes.json"))["nhanes"]
deep = json.load(open(R + "kaggle-deepsurv/summary_tuned_deepsurv.json"))
deep["nhanes"] = json.load(open(R + "kaggle-deepsurv/summary_tuned_deepsurv_nhanes.json"))["nhanes"]
ORDER = [("actg320", "ACTG 320"), ("whas500", "WHAS500"), ("gbsg2", "GBSG2"), ("flchain", "flchain"), ("nhanes", "NHANES")]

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
