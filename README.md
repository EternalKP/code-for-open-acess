## Directory layout

```text
.
├─ README.md
├─ .gitignore
├─ requirements.txt
└─ code/
   ├─ run_all.py
   ├─ config.py
   ├─ ref_fill.py
   ├─ build_sequences.py
   ├─ modeling_core.py
   ├─ train_dynamic.py
   ├─ summarize_results.py
   ├─ extreme_and_subgroup.py
   ├─ build_external_test.py
   ├─ external_validation.py
   └─ make_workbook.py
```

## What each file does

| File | Purpose |
|---|---|
| [run_all.py](./code/run_all.py) | Experiment entry point and orchestrator: runs sequence construction, repeated internal cross-validation, result summarization, large-error and subgroup analyses, external test-set construction, external validation and Excel summarization in order. Supports `--jobs` (default 16) and `--skip-build` (skip rebuilding tensors and use existing caches). |
| [config.py](./code/config.py) | Central configuration for paths, landmarks, random seeds, outcome definitions and learner mapping. The seven landmarks are hospital days 0, 1, 3, 5, 7, 10 and 13; internal validation uses 3 repeats of 10-fold cross-validation with seeds 42, 43 and 44. Importing the module creates the data, result and audit directories. |
| [ref_fill.py](./code/ref_fill.py) | Parses a laboratory item's reference range into numeric fill candidates: midpoint for a range, conversion of one-sided limits by the existing rules, coding of qualitative results, and an item-level fallback. Used by dynamic imputation when an item has no observation yet. |
| [build_sequences.py](./code/build_sequences.py) | Rebuilds observation sequences from the report-level laboratory cache. It first checks daily cleaned-table means and report counts, then constructs a dynamic tensor of shape `(7, 1,075, 112, 7)`, observation counts, and means of the current observations. `interpolate_sequence` and `seq_from_prefix` implement the rules that switch with the number of available observations. |
| [modeling_core.py](./code/modeling_core.py) | Creates fixed-configuration GBR, MLP, RF and Ridge (implemented as `RidgeCV`) estimators; implements RMSE, MAE, R², calibration intercept/slope, rounding and clipping for ordinal outcomes, exact agreement, adjacent accuracy and mean absolute grade error; and implements 0.5%/99.5% winsorization and z-score standardization fitted on training data only. The MLP L2 penalty is fixed at 10. |
| [train_dynamic.py](./code/train_dynamic.py) | Main internal-validation program. For each outcome and outer fold: admission-only prediction uses linear regression; static mean and dynamic imputation each fit **one** model with the corresponding learner, weighting the seven landmark snapshots of training patients equally. The model then predicts held-out patients at every landmark without refitting or changing across landmarks. Preprocessing and reference-value medians come from the training fold only. The item set reuses the fold-specific Spearman selections saved by the preceding analysis. Outputs metrics for the 30 outer folds and out-of-fold predictions. |
| [summarize_results.py](./code/summarize_results.py) | Summarizes cohort characteristics, laboratory data availability at each landmark, fold-metric means/standard deviations, paired fold differences, pooled out-of-fold metrics, and patient-level paired bootstrap differences and 95% intervals (2,000 resamples). Pooled metrics are computed after averaging each patient's predictions over the three repeats. |
| [extreme_and_subgroup.py](./code/extreme_and_subgroup.py) | Day-7 risk analyses: counts large errors of at least 2, 3 and 4 grades and weighted adjacent accuracy for the nine ordinal scales; defines high-monitoring patients by the top quartile of cumulative testing volume or by any item being measured at least 3 times, then compares characteristics and performance. Reads saved out-of-fold predictions only and does not refit models. The final manuscript reports large ordinal errors; the high-monitoring subgroup and MBI-specific tables are historical or exploratory outputs. |
| [build_external_test.py](./code/build_external_test.py) | Excludes all 1,075 development patients from the 3,138 model-eligible patients in the large cohort, yielding 2,063 non-overlapping independent external test patients. Checks report-level data against the cleaned daily table and constructs the external dynamic tensor with the same rules. Does not fit models. |
| [external_validation.py](./code/external_validation.py) | Refits final models on all 1,075 development patients using seven snapshots, then evaluates them on the 2,063 independent external patients. For each outcome, items are selected once using all development patients by the absolute Spearman correlation between the 14-day trajectory mean and the discharge score. The same learners, hyperparameters and preprocessing are retained; external patients do not contribute to item selection, model fitting or estimation of preprocessing parameters. Saves external metrics and predictions, selected items, cohort descriptions and model objects. |
| [make_workbook.py](./code/make_workbook.py) | Assembles existing summary tables into an 18-worksheet Excel workbook with basic formatting. This is a presentation aid that does not participate in calculations or inference; it includes historical MBI sheets, whereas the final manuscript reports only the nine motor, balance and walking scales. |

## Methodological notes

### One fixed prediction model within each outcome

Each outcome has one learner fixed in advance; all seven landmarks and all levels of data availability for that outcome share one fitted model. In internal validation, this model is trained once on the seven snapshots from the outer-training patients only: the corresponding admission score is supplied as an always-available input, and laboratory inputs are constructed from information available through each landmark. Held-out patients are used only for prediction and evaluation. Static mean and dynamic imputation each fit their own model, but for a given outcome and strategy the same model is used at every landmark.

The fixed configurations for the nine outcomes in the final manuscript are:

| Outcome | Meaning | Learner | Number of selected items (`K`) |
|---|---|---|---:|
| BLL-L | Left lower-limb Brunnstrom stage | MLP | 10 |
| BUL-L | Left upper-limb Brunnstrom stage | RF | 15 |
| BUL-R | Right upper-limb Brunnstrom stage | GBR | 15 |
| BH-L | Left hand Brunnstrom stage | RF | 15 |
| BH-R | Right hand Brunnstrom stage | RF | 15 |
| BLL-R | Right lower-limb Brunnstrom stage | Ridge | 15 |
| SeatedB | Seated balance | MLP | 15 |
| StandingB | Standing balance | RF | 15 |
| Holden | Holden walking classification | RF | 15 |

The code also retains the historical outcome **MBI (modified Barthel Index, GBR, K=15)**. It is a branch of the original final-experiment code that was not removed. The final manuscript does not report MBI at all and does not include MBI in the statistics for the nine ordinal outcomes; when reading outputs, exclude MBI rows, MBI-only worksheets and MBI tables from the high-monitoring subgroup.

### Count-adaptive dynamic imputation

For each patient, laboratory item and landmark, count the raw quantitative reports available through that landmark day (`n`):

| `n` | Input construction |
|---:|---|
| 0 | Median of the reference-fill records for that item in the training fold; 0 if no value is available. External validation uses reference values from the full development cohort. |
| 1 | Repeat that observation across all seven positions. |
| 2 | Linearly interpolate from observation index 0 to 1 at seven equally spaced positions. |
| 3–6 | Cubically interpolate over observation indices at seven equally spaced positions; fall back to linear interpolation if interpolation fails or returns non-finite values. |
| ≥7 | Sort by actual laboratory time and use the first seven raw observations directly. |

At each landmark `t`, the dynamic input is built only from admission information and laboratory reports with `day <= t`; later values are never used. The static mean strategy `StaticMean` instead averages the observations available through the current landmark and repeats that mean in all seven positions, likewise using the reference value when no observation is available. The admission-only strategy `AdmissionOnly` is a linear regression using only the admission score for the same outcome and gives identical predictions at every landmark. Once fitted, models are not recalibrated. For ordinal outcomes, continuous predictions are rounded and clipped to the valid grade range of the scale before exact agreement, adjacent accuracy (within one grade) and mean absolute grade error are computed.


### Environment

The original validation environment was Windows with Anaconda Python 3.11.5. Tested versions of the direct dependencies were numpy 1.24.3, pandas 2.0.3, scipy 1.11.1, scikit-learn 1.3.0, joblib 1.2.0, pyarrow 11.0.0 and openpyxl 3.0.10; see [requirements.txt](./requirements.txt).

```powershell
python -m pip install -r requirements.txt
python code\run_all.py --jobs 16
```
