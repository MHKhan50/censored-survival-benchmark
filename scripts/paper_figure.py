"""Figure 1: tuned model minus Cox in Uno's C, mean and range over 20 splits, per cohort."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys; sys.path.insert(0, "scripts")
from paper_data import load
t, _ = load()
ds = t
for c in t:
    if c in ds and "deepsurv_minus_cox" in ds[c]:
        t[c]["deepsurv_minus_cox"] = ds[c]["deepsurv_minus_cox"]
cohorts = [("actg320", "ACTG 320\n(96 events)"), ("whas500", "WHAS500\n(215)"), ("gbsg2", "GBSG2\n(299)"),
           ("flchain", "flchain\n(2,166)"), ("nhanes", "NHANES\n(4,448)")]
fig, ax = plt.subplots(figsize=(6.4, 3.1))
for k, (name, col, key) in enumerate([("Discrete-time GBM", "#1F4E9C", "dt_gbm_minus_cox"),
                                       ("Random survival forest", "#E3A800", "rsf_minus_cox"),
                                       ("DeepSurv", "#C8102E", "deepsurv_minus_cox")]):
    for i, (c, _) in enumerate(cohorts):
        d = t[c][key]; y = i + (0.2, 0.0, -0.2)[k]
        ax.plot([d["uno_min"], d["uno_max"]], [y, y], color=col, lw=1.6)
        ax.plot(d["uno_mean"], y, "o", color=col, ms=5, label=name if i == 0 else None)
ax.axvline(0, color="#999", lw=0.8)
ax.set_yticks(range(len(cohorts))); ax.set_yticklabels([c[1] for c in cohorts], fontsize=8)
ax.set_xlabel("Tuned model minus Cox, Uno's C (dot: mean; line: smallest to largest of 20 splits)", fontsize=8)
ax.tick_params(axis="x", labelsize=8); ax.legend(fontsize=8, frameon=False, loc="lower left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("paper/fig_differences.pdf"); print("ok")
