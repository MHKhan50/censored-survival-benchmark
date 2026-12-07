"""Figures 2-4 of the paper. Colours: blue, yellow, red, light green."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

B, Y, R, G = "#1F4E9C", "#E3A800", "#C8102E", "#5FA65A"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
t = json.load(open("results/summary_tuned.json"))
t["nhanes"] = json.load(open("results/kaggle-nhanes-tuned20/summary_tuned_nhanes.json"))["nhanes"]
ds = json.load(open("results/kaggle-deepsurv/summary_tuned_deepsurv.json"))
ds["nhanes"] = json.load(open("results/kaggle-deepsurv/summary_tuned_deepsurv_nhanes.json"))["nhanes"]
coh = [("actg320", "ACTG 320"), ("whas500", "WHAS500"), ("gbsg2", "GBSG2"), ("flchain", "flchain"), ("nhanes", "NHANES")]

# Fig 2: Uno's C per cohort, four model families
fig, ax = plt.subplots(figsize=(6.4, 2.8)); w = 0.2; x = np.arange(len(coh))
for k, (lab, get, col) in enumerate([("Cox", lambda c: t[c]["cox"], B), ("GBM", lambda c: t[c]["dt_gbm"], Y),
                                     ("RSF", lambda c: t[c]["rsf"], G), ("DeepSurv", lambda c: ds[c]["deepsurv"], R)]):
    m = [get(c)["uno"]["mean"] for c, _ in coh]
    err = [[get(c)["uno"]["mean"] - get(c)["uno"]["lo"] for c, _ in coh], [get(c)["uno"]["hi"] - get(c)["uno"]["mean"] for c, _ in coh]]
    ax.bar(x + (k - 1.5) * w, m, w, yerr=err, color=col, label=lab, capsize=1.5, error_kw={"lw": 0.7})
ax.set_xticks(x); ax.set_xticklabels([n for _, n in coh]); ax.set_ylim(0.55, 0.9); ax.set_ylabel("Uno's C (tuned, 20 splits)")
ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig("paper/fig_uno_by_cohort.pdf")

# Fig 3: IBS relative to Kaplan-Meier: Cox against the censoring-blind classifier
fig, ax = plt.subplots(figsize=(5.4, 2.6)); w = 0.35
for k, (lab, key, col) in enumerate([("Cox", "cox", B), ("Naive GBM (censoring ignored)", "naive_gbm", R)]):
    v = [t[c][key]["ibs"]["mean"] / t[c]["kaplan_meier"]["ibs"]["mean"] for c, _ in coh]
    ax.bar(x + (k - 0.5) * w, v, w, color=col, label=lab)
ax.axhline(1, color="black", lw=0.9, ls="--"); ax.set_ylim(0, 1.6)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in coh]); ax.set_ylabel("IBS relative to Kaplan-Meier\n(lower is better)")
ax.plot([], [], "k--", lw=0.9, label="Kaplan-Meier (no covariates)")
ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.tight_layout(); fig.savefig("paper/fig_ibs_vs_km.pdf")

# Fig 4: gain of the best machine-learning model over Cox against the number of events
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for lab, key, src, col, mk in (("GBM", "dt_gbm_minus_cox", t, Y, "o"), ("RSF", "rsf_minus_cox", t, G, "s"),
                               ("DeepSurv", "deepsurv_minus_cox", ds, R, "^")):
    ev = [t[c]["data"]["events"] for c, _ in coh]; g = [src[c][key]["uno_mean"] for c, _ in coh]
    ax.plot(ev, g, mk, color=col, ms=6, label=lab)
for (c, n), dy in zip(coh, (-0.036, -0.030, 0.024, 0.012, 0.012)):
    ax.annotate(n, (t[c]["data"]["events"], dy), ha="center", fontsize=7, color="#555")
ax.axhline(0, color="#999", lw=0.8); ax.set_xscale("log"); ax.set_ylim(-0.04, 0.03); ax.set_xlim(60, 10000)
ax.set_xlabel("Number of events (log scale)"); ax.set_ylabel("Model minus Cox, Uno's C\n(mean of 20 splits)")
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig("paper/fig_gain_vs_events.pdf")
print("ok")
