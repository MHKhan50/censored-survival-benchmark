"""Result files behind the paper (revision of December 2026): one place, so every table and figure reads the same runs.

tuned: the four small cohorts from one run with every model tuned (Cox L2 grid 1e-3 to 1e6), NHANES (ages 20-79)
from the tuned run plus the DeepSurv run on the same splits. default: the untuned runs.
"""
import json

R = "results/"
ORDER = [("actg320", "ACTG 320"), ("whas500", "WHAS500"), ("gbsg2", "GBSG2"), ("flchain", "flchain"), ("nhanes", "NHANES")]


def load():
    tuned = json.load(open(R + "revision/summary_tuned_deepsurv.json"))
    nh = json.load(open(R + "revision/summary_tuned_nhanes.json"))["nhanes"]
    nh_ds = json.load(open(R + "revision/summary_tuned_deepsurv_nhanes.json"))["nhanes"]
    assert abs(nh["cox"]["uno"]["mean"] - nh_ds["cox"]["uno"]["mean"]) < 1e-12, "NHANES runs must share splits"
    nh["deepsurv"], nh["deepsurv_minus_cox"] = nh_ds["deepsurv"], nh_ds["deepsurv_minus_cox"]
    nh["chosen_params"]["deepsurv"] = nh_ds["chosen_params"]["deepsurv"]
    tuned["nhanes"] = nh
    default = json.load(open(R + "summary_rsf.json"))
    default["nhanes"] = json.load(open(R + "revision/summary_rsf_nhanes.json"))["nhanes"]
    return tuned, default
