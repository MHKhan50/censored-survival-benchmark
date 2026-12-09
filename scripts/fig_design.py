"""Figure 1: study design."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from design_fig import draw

draw([
    ("Five cohorts", ["ACTG 320 (1,151)", "WHAS500 (500)", "GBSG2 (686)", "flchain (7,871)", "NHANES (27,964)",
                      "", "96 to 5,732 events", "post-outcome", "columns removed"], "blue"),
    ("Split", ["70% train / 30% test", "stratified by event", "20 seeds", "", "imputation and",
               "scaling fitted", "on train only"], "yellow"),
    ("Tuning (train only)", ["3-fold CV", "on Uno's C", "", "Cox: L2 penalty", "GBM: rate, leaves",
                             "RSF: leaf, features", "DeepSurv: width,", "dropout, rate"], "green"),
    ("Models", ["Cox (reference)", "discrete-time GBM", "survival forest (RSF)", "DeepSurv", "",
                "naive GBM", "(ignores time)", "Kaplan-Meier (floor)"], "blue"),
    ("Evaluation (test)", ["Harrell's C", "Uno's C", "integrated Brier", "", "difference from Cox",
                           "per split", "splits better", "leakage check"], "red"),
], "paper/fig_design.pdf")
