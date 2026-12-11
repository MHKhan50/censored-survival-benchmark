# Cox vs Machine-Learning Survival Models on Censored Cohorts

**On real cohorts where many people are still alive at the end of follow-up, does a machine-learning survival model
beat the Cox model? And which evaluation mistakes change the answer?**

Version `0.2.0` · Python 3.9+ · numpy, pandas, scipy, scikit-learn, scikit-survival (RSF) · CPU: four cohorts about 1 minute; NHANES about 1 hour

## Data
Four public censored cohorts, as distributed with scikit-survival and downloaded from its GitHub repository (not
committed):

| Cohort | People | Events | Features | Outcome |
|---|---|---|---|---|
| flchain (Dispenzieri et al., 2012) | 7,871 | 2,166 | 6 | death; Mayo Clinic general population aged 50+, serum free light chains |
| GBSG2 (Schumacher et al., 1994) | 686 | 299 | 9 | breast-cancer recurrence-free survival |
| WHAS500 (Hosmer et al., 2008) | 500 | 215 | 14 | death after myocardial infarction |
| ACTG 320 (Hosmer et al., 2008) | 1,151 | 96 | 16 | AIDS-defining event or death |

Columns that are known only after the outcome or that duplicate it are removed (flchain: cause of death, sample year,
FLC group; ACTG 320: the death-only time and status, the duplicate treatment code). Three flchain records with zero
follow-up are dropped.

A fifth, large cohort (`--cohorts nhanes`, `src/survbench/nhanes.py`): **NHANES 1999-2010** adults aged 20-79 linked to
the NCHS public-use mortality file (follow-up to 2019), downloaded from CDC/NCHS. It has 26,425 people, 4,448 deaths and
15 features: age, sex, four race/ethnicity indicators and nine routine blood measures (ages 80 and over are top-coded
in NHANES, so they are left out). Records with any blood measure missing are
dropped.

## Models
- **Cox** proportional hazards (Breslow ties, small L2 penalty), written out in numpy/scipy and checked in a test that
  recovers a known coefficient.
- **Discrete-time GBM:** person-period rows over 10 event-time intervals, gradient boosting for the hazard in each.
- **Random survival forest** (scikit-survival, 300 trees) and **DeepSurv** (two-layer network with the Cox partial
  likelihood).
- **Naive GBM:** a classifier of "event observed" that ignores follow-up time, treating censored people as survivors
  (a common mistake).
- **Kaplan-Meier** with no covariates as the floor.

Preprocessing (median imputation with indicators, scaling) is fitted on the training part only.

## Evaluation
20 repeated 70/30 splits, stratified by event. Metrics on the test part: Harrell's C, **Uno's C** (censoring-weighted,
truncated at the 80th percentile of training times) and the **integrated Brier score** with censoring weights (Graf et
al., 1999) over ten times between the 10th and 80th percentiles of training event times; the censoring distribution is
estimated on the training part. Ranges are the 2.5th to 97.5th percentiles over splits.

## Results
Every model tuned by 3-fold cross-validation inside each training split (Cox L2 grid 10^-3 to 10^6). Uno's C / integrated
Brier score, mean over 20 splits; paper: `paper/main.pdf`.

| Cohort | People | Events | Cox | GBM | RSF | DeepSurv | KM (IBS) |
|---|---|---|---|---|---|---|---|
| ACTG 320 | 1,151 | 96 | **0.731** / 0.0402 | 0.710 / 0.0413 | 0.717 / **0.0398** | 0.707 / 0.0429 | 0.0411 |
| WHAS500 | 500 | 215 | **0.764** / 0.1521 | 0.757 / 0.1523 | 0.763 / **0.1497** | 0.752 / 0.1519 | 0.1869 |
| GBSG2 | 686 | 299 | 0.657 / 0.1592 | 0.655 / 0.1568 | **0.675** / **0.1524** | 0.657 / 0.1565 | 0.1727 |
| flchain | 7,871 | 2,166 | 0.794 / 0.0844 | 0.796 / 0.0806 | 0.792 / 0.0806 | **0.797** / **0.0804** | 0.1070 |
| NHANES | 26,425 | 4,448 | 0.847 / 0.0540 | 0.848 / **0.0533** | 0.846 / 0.0535 | **0.850** / **0.0533** | 0.0699 |

Model minus Cox in Uno's C: mean [smallest, largest] over 20 splits, and splits where the model is better.

| Cohort | GBM - Cox | RSF - Cox | DeepSurv - Cox |
|---|---|---|---|
| ACTG 320 | -0.020 [-0.079, +0.037], 4 | -0.014 [-0.052, +0.055], 5 | -0.024 [-0.117, +0.040], 5 |
| WHAS500 | -0.008 [-0.034, +0.023], 4 | -0.002 [-0.023, +0.027], 8 | -0.012 [-0.035, +0.007], 4 |
| GBSG2 | -0.002 [-0.047, +0.023], 8 | **+0.018** [-0.012, +0.062], 17 | +0.000 [-0.026, +0.027], 10 |
| flchain | +0.002 [-0.001, +0.006], 16 | -0.001 [-0.006, +0.005], 6 | +0.003 [-0.005, +0.007], 18 |
| NHANES | +0.001 [-0.002, +0.003], 14 | -0.000 [-0.004, +0.004], 8 | +0.003 [+0.000, +0.007], 20 |

![Model minus Cox by cohort](docs/fig_differences.png)

1. **No family wins everywhere.** The forest beats Cox on GBSG2; Cox is best or level on ACTG 320 and WHAS500; DeepSurv
   leads on the two largest cohorts by 0.003.
2. **Even with 26,425 people the gain is under half a point of C.**
3. **Single splits can tell either story:** on ACTG 320 the boosted model's difference from Cox runs from -0.079 to +0.037.
4. **Tune the baseline too.** With a Cox grid that stopped at a penalty of 1, boosting led on flchain by 0.004 in 20 of 20
   splits; with the wider grid, by 0.002 in 16.
5. **The C-index misses censoring mistakes.** The naive classifier ranks as well as Cox but its survival estimates are
   worse than Kaplan-Meier on every cohort (IBS 0.077 against 0.070 on NHANES).
6. **Leakage:** one post-outcome variable on flchain lifts Uno's C from 0.79 to 0.93.

Result files: `results/revision/` (tuned runs used in the paper), `results/summary_rsf.json` and
`results/revision/summary_rsf_nhanes.json` (defaults).

## Run
```bash
bash scripts/run.sh
```
Output: `results/summary.json`.

## Related work
- Cox (1972). Regression models and life-tables. JRSS B.
- Uno, Cai, Pencina, D'Agostino and Wei (2011). On the C-statistics for evaluating overall adequacy of risk prediction
  procedures with censored survival data. Statistics in Medicine.
- Graf, Schmoor, Sauerbrei and Schumacher (1999). Assessment and comparison of prognostic classification schemes for
  survival data. Statistics in Medicine.
- Kvamme, Borgan and Scheel (2019). Time-to-event prediction with neural networks and Cox regression. JMLR.
- Pölsterl (2020). scikit-survival: a library for time-to-event analysis built on top of scikit-learn. JMLR.

## Licence and citation
Code: MIT. See `CITATION.cff`. The cohorts keep their original terms; cite the studies above.
