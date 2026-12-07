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

A fifth, large cohort (`--cohorts nhanes`, `src/survbench/nhanes.py`): **NHANES 1999-2010** adults aged 20-84 linked to
the NCHS public-use mortality file (follow-up to 2019), downloaded from CDC/NCHS. It has 27,964 people, 5,732 deaths and
15 features: age, sex, race/ethnicity and nine routine blood measures. Records with any blood measure missing are
dropped.

## Models
- **Cox** proportional hazards (Breslow ties, small L2 penalty), written out in numpy/scipy and checked in a test that
  recovers a known coefficient.
- **Discrete-time GBM:** person-period rows over 10 event-time intervals, gradient boosting for the hazard in each.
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
Uno's C (higher is better) and integrated Brier score (lower is better), mean over 20 splits [range].

| Cohort | Cox: Uno C | GBM: Uno C | Naive: Uno C | Cox: IBS | GBM: IBS | Naive: IBS | KM: IBS |
|---|---|---|---|---|---|---|---|
| flchain | 0.792 [0.781, 0.803] | 0.795 [0.784, 0.805] | 0.792 | 0.081 | 0.081 | 0.127 | 0.107 |
| GBSG2 | 0.656 [0.624, 0.702] | 0.636 [0.590, 0.672] | 0.622 | 0.158 | 0.168 | 0.245 | 0.173 |
| WHAS500 | 0.765 [0.728, 0.804] | 0.750 [0.720, 0.799] | 0.744 | 0.145 | 0.161 | 0.218 | 0.187 |
| ACTG 320 | 0.730 [0.623, 0.800] | 0.699 [0.631, 0.746] | 0.689 | 0.039 | 0.043 | 0.054 | 0.041 |

GBM minus Cox, Uno's C, per split:

| Cohort | Mean | Smallest | Largest | Splits where GBM is better |
|---|---|---|---|---|
| flchain | +0.003 | −0.000 | +0.008 | 19 of 20 |
| GBSG2 | −0.020 | −0.081 | +0.019 | 3 of 20 |
| WHAS500 | −0.015 | −0.044 | +0.009 | 4 of 20 |
| ACTG 320 | −0.030 | −0.117 | +0.027 | 5 of 20 |

**Random survival forest** (scikit-survival, 300 trees, minimum leaf 15; same 20 splits; `results/summary_rsf.json`).
Uno's C / integrated Brier score, mean over splits, and RSF minus Cox per split:

| Cohort | Cox | Discrete-time GBM | Random survival forest | RSF − Cox, Uno's C [smallest, largest] | Splits where RSF is better (C / IBS) |
|---|---|---|---|---|---|
| flchain | 0.792 / 0.081 | 0.795 / 0.081 | 0.791 / 0.081 | −0.000 [−0.009, +0.006] | 10 / 15 of 20 |
| GBSG2 | 0.656 / 0.158 | 0.636 / 0.168 | **0.679 / 0.151** | **+0.022** [−0.011, +0.050] | **18 / 19 of 20** |
| WHAS500 | 0.765 / 0.145 | 0.750 / 0.161 | 0.766 / 0.150 | +0.001 [−0.026, +0.019] | 11 / 6 of 20 |
| ACTG 320 | **0.730 / 0.039** | 0.698 / 0.043 | 0.719 / 0.040 | −0.011 [−0.080, +0.056] | 6 / 8 of 20 |

**Tuned models.** Every model's hyperparameters chosen by 3-fold cross-validation (Uno's C) inside each training
split: Cox penalty (0.001-1), GBM learning rate and leaves, RSF leaf size and features (`--tune`; same 20 splits;
`results/summary_tuned.json`, which also lists the settings chosen in every split).

| Cohort | Cox | GBM | RSF | GBM − Cox (splits better) | RSF − Cox (splits better) |
|---|---|---|---|---|---|
| flchain | 0.792 / 0.081 | **0.796** / 0.081 | 0.792 / 0.081 | +0.004 (**20 of 20**) | +0.000 (12 of 20) |
| GBSG2 | 0.657 / 0.158 | 0.655 / 0.157 | **0.675 / 0.152** | −0.001 (9 of 20) | **+0.019 (17 of 20)** |
| WHAS500 | **0.765 / 0.145** | 0.756 / 0.152 | 0.763 / 0.150 | −0.008 (7 of 20) | −0.002 (10 of 20) |
| ACTG 320 | **0.734 / 0.039** | 0.710 / 0.041 | 0.717 / 0.040 | −0.024 (3 of 20) | −0.017 (4 of 20) |

Uno's C / integrated Brier score, mean over 20 splits. Tuning picked the strongest Cox penalty (1.0) in most splits
and the shallowest GBM trees (7 leaves, learning rate 0.03), a sign that these cohorts reward simple models.

Leakage check on flchain: adding one post-outcome variable (whether a cause of death is recorded) raises Uno's C from
0.79 to **0.93** for both models.

### The large cohort: NHANES 1999-2010 with mortality follow-up
Results come from the Kaggle CPU notebooks `notebooks/nhanes_survival_cpu.ipynb` and `nhanes_tuned_20splits_cpu.ipynb`.
They are in `results/kaggle-nhanes/` and `results/kaggle-nhanes-tuned20/`. Every number below is over the same 20
splits.

| Model | Uno's C, defaults | Uno's C, tuned | IBS, tuned (lower is better) |
|---|---|---|---|
| Kaplan-Meier | 0.500 | 0.500 | 0.0833 |
| Cox | 0.857 | 0.857 | 0.0587 |
| Discrete-time GBM | 0.859 | 0.859 | **0.0580** |
| Random survival forest | 0.858 | 0.859 | **0.0580** |
| Naive GBM (censoring ignored) | 0.857 | 0.857 | 0.0928 |

The table below gives each model's difference from Cox, tuned, over 20 splits:

| Model | Uno's C [smallest, largest] | Splits better on Uno's C | IBS | Splits better on IBS |
|---|---|---|---|---|
| Discrete-time GBM | +0.0021 [−0.0016, +0.0041] | 18 of 20 | −0.0008 | 20 of 20 |
| Random survival forest | +0.0015 [−0.0011, +0.0041] | 15 of 20 | −0.0008 | 20 of 20 |

With default settings the picture is the same: the GBM gains +0.0022 (better in 18 of 20 splits) and the forest
gains +0.0013 (15 of 20). Tuning changes almost nothing at this size. Cox chose the largest penalty in the grid (1.0) in every split, which is negligible with 28,000 people.

### A neural model: DeepSurv
DeepSurv (Katzman et al., 2018) is a two-layer network trained with the Cox partial likelihood. Its width, dropout
and learning rate are tuned inside each split like the other models (`--with-deepsurv`;
`notebooks/deepsurv_tuned_cpu.ipynb`; `results/kaggle-deepsurv/`). Tuned, 20 splits:

| Cohort | Cox | DeepSurv | DeepSurv − Cox [smallest, largest] | Splits better |
|---|---|---|---|---|
| ACTG 320 | **0.734** | 0.707 | −0.027 [−0.113, +0.032] | 5 of 20 |
| WHAS500 | **0.765** | 0.752 | −0.013 [−0.028, +0.011] | 2 of 20 |
| GBSG2 | 0.657 | 0.657 | +0.001 [−0.027, +0.026] | 11 of 20 |
| flchain | 0.792 | **0.797** | +0.005 [−0.002, +0.008] | 19 of 20 |
| NHANES | 0.857 | **0.861** | +0.004 [+0.002, +0.006] | 20 of 20 |

The neural model follows the trees, more sharply. It is the best model on the two large cohorts, but by under half a
point of C. It is level on GBSG2 and the worst on the two smallest cohorts.

**What the numbers say**
1. **Which model, and which cohort, matter more than "ML or not", and tuning does not change that.** With every model
   tuned inside each split, the forest still beats Cox on GBSG2 (+0.019, 17 of 20 splits), the boosted model now edges
   ahead on the large flchain cohort in all 20 splits but by only 0.004, both tie with Cox on WHAS500, and Cox stays
   ahead on ACTG 320, which has only 96 events. A claim that "ML beats Cox" or "Cox is enough" needs the cohort, the
   model and the tuning named.
2. **One split can tell either story.** On ACTG 320 the difference ranges from −0.117 to +0.027 across splits, and the
   GBM wins 5 of 20. A paper reporting a single split could honestly claim either model is better.
3. **The C-index does not see the censoring mistake; the Brier score does.** The naive classifier ranks people almost
   as well as Cox on flchain (Uno's C 0.792), but its survival estimates are worse than having no covariates at all
   (IBS 0.127 against 0.107 for Kaplan-Meier). Discrimination alone is not enough to judge a survival model.
4. **With 28,000 people the ML models win consistently, but by very little.** On NHANES the boosted model beats Cox in
   18 of 20 splits and gives better survival estimates in all 20. The gain, however, is about 0.002 in C, a fifth of a
   point. More data makes the ML advantage reliable, but it does not make it large. With routine blood measures and
   age, a well-specified Cox model captures nearly all the signal. The naive classifier again ranks as well as the
   others but gives the worst survival estimates (IBS 0.093, against 0.083 for Kaplan-Meier).
5. **A single leaked variable looks like a breakthrough.** A jump from 0.79 to 0.93 is what leakage looks like; any
   survival result far above the field should be checked for post-outcome information first.

**Limits.** Five cohorts, three model families, hyperparameter grids are small (four to six settings per model); the discrete-time
survival function is read at the start of each interval, which slightly overstates survival; no external validation
across cohorts.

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
