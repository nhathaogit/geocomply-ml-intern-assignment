# GeoComply Session Data Analysis

## Assignment requirements and proposed approach

| Requirement | Proposed approach |
| --- | --- |
| Train and evaluate a risk model | Use logistic regression and measure the contribution of features from all four raw fields. |
| Score a stream and recover from bad records | Replay the CSV in file order with a Python worker and write one risk score per session. |
| Make the submission reproducible | Include the trained artifact, pinned dependencies, a Makefile, and exact README commands. Verify from a fresh checkout without retraining. |

Submit a public GitHub repository with incremental commits. [Assignment brief](ASSIGNMENT.md)

## Data coverage

| Dataset | Sessions | Accounts | Labels |
| --- | ---: | ---: | --- |
| Training | 15,368 | 140 | 646 suspicious (4.20%) |
| Replay stream | 4,430 | 40 | Unavailable |

The datasets cover Septemberâ€“October 2026 UTC with no shared accounts or duplicate session IDs within either file. Valid replay timestamps are ordered.

![Class imbalance and missing values](eda_output/01_labels_and_missing.png)

Training has about 23 normal sessions per suspicious session. Sensor consistency is missing in about 4% of both sets. Battery level is missing in 6.54% of train and 7.38% of replay. Eight replay sessions have unexpected field issues, two each with blank timestamps, invalid JSON, blank handshake times, or non-numeric retry counts. [Data quality counts](eda_output/data_quality.csv) Â· [Training counts by account](eda_output/train_by_account.csv)

![Numeric distributions](eda_output/02_numeric_distributions.png)

The clearest median differences between normal and suspicious training sessions are handshake time (58.06 vs. 221.11 ms), retry count (1 vs. 3), and sensor consistency (0.858 vs. 0.178).

![Categorical distributions](eda_output/03_categorical_distributions.png)

Wi-Fi usage drops from 59.80% in train to 56.55% in replay, while cellular rises from 31.55% to 35.12%. OS and build channel shares change less.

## Conclusions from data coverage

### 1. Method decisions

Use account-grouped cross-validation and report Average Precision against each fold's positive rate. Compare logistic regression with and without features derived from the four raw fields using the same folds. This estimates performance on unseen accounts within the observed period. Replay prediction quality remains unknown without labels.

### 2. Data handling decisions

Extract sensor statistics, permission counts and flags, UTC time features, and client version information. Share preprocessing between training and replay, and fit it within each training fold.

Replay in file order, log recoverable field errors, and pass affected fields through missing-value handling. Verify one finite score in [0, 1] for each of the 4,430 input IDs, including all eight affected sessions. If the model artifact cannot load, fail at startup with a clear error.

## Pre-experiment protocol

**Split.** Use five folds with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `sessions_train.csv` in its original row order. Group by `account_id` and save the validation fold for each session. Before fitting, verify zero account overlap and both labels in every fold, then record the account count, session count, and positive rate per fold. Reuse the saved assignments for every configuration.

| Configuration | Inputs |
| --- | --- |
| M0 | Constant score. Its Average Precision equals the positive rate of each validation fold. |
| M1 | Logistic regression on existing numeric and categorical features, excluding IDs and the label. |
| M2 | The same logistic regression and settings, with features from the four raw fields added to M1. |

**Fit and compare.** Use median imputation and scaling for numeric features, and one-hot encoding with support for unseen categories. Fit all learned preprocessing on the training partition of each fold. Keep model settings fixed across M1 and M2. Save out-of-fold scores and apply the metrics below to the same validation folds. The replay emits a score for every session.

**Select and verify.** Review the fold-level differences before choosing the final feature set. If the gain is inconsistent, report that finding. Refit the selected configuration on all labelled sessions and export the fitted pipeline. Use the unlabelled replay for the operational checks defined above.

## Metrics and interpretation

| Question | Metrics | Interpretation |
| --- | --- | --- |
| How well does the model rank suspicious sessions? | **Average Precision (AP)** as the primary metric, positive rate as its reference, and ROC AUC as a secondary metric. Plot precision-recall curves. | Compare ranking quality under class imbalance. Read AP alongside each fold's positive rate. |
| How many positives can reviewers find with limited capacity? | Precision, recall, and positive counts in the top **1%, 5%, and 10%** of validation sessions by score. Compute each budget within each fold. | Show how many flagged sessions are genuinely positive and how many positives the budget misses. These budgets are illustrative. |
| Do the engineered features add value? | Paired M2 minus M1 differences in AP and recall at the 5% budget. Report each fold, plus the mean and standard deviation. | Check whether the gain holds across unseen-account folds. |
| Does performance vary across conditions? | Positive counts, prevalence, and AP by connection type and by whether either routinely missing feature is absent. | Treat slices as exploratory and flag low positive support. Skip AP where a slice contains only one class. |
| Is replay complete and resilient? | Score coverage, duplicate or out-of-order IDs, invalid scores, recoverable errors logged, and coverage of the eight affected sessions. | Require 4,430 valid scores in input order and 8/8 affected sessions scored. Replay labels are unavailable. |
| What resources does replay use? | Model-load time, total replay time, throughput, p50/p95 per-record scoring latency, and peak memory. | Separate startup from per-record scoring and report the runtime environment with the measurements. |

Keep fold-level results and validation session counts alongside aggregates. Report fold standard deviation as variability across splits. If scores are later interpreted as probabilities, evaluate calibration separately with a reliability curve and Brier score against a constant training-prevalence predictor.

## Hardware and runtime plan

- **Training:** Use a CPU-only environment. Budget 2 CPU cores and 4 GB of RAM for feature extraction and five-fold validation. Run folds sequentially to limit peak memory.
- **Replay:** Start with one CPU worker. Budget 1 CPU core and 1 GB of RAM. Read one record at a time and load the artifact once per run.
- **Verification:** Record the CPU, RAM, Python version, training time, replay throughput, median and p95 scoring latency, and peak process memory. Measure model-load time separately. The resource budgets are planning targets pending a full run.

## Environment

| Item | Planned setup |
| --- | --- |
| Target runtime | 64-bit Python 3.13 on Linux. Use Windows for local development and a clean Linux environment for submission verification. |
| Setup | Create a project-local virtual environment with `python -m venv .venv`. Use GNU Make for the submission commands. |
| Dependencies | Use NumPy, pandas and scikit-learn for training and scoring, and Matplotlib for EDA. Pin the full dependency set after the first successful run. |
| Entry points | `make setup` installs dependencies, `make train` reproduces the artifact, and `make run` replays the stream using the supplied artifact. Resolve paths relative to the project and document any overrides in the README. |

Record the exact Python and dependency versions from the clean Linux run. Verify that `make setup` followed by `make run` produces the expected scores from a fresh checkout. Training and replay should work locally after setup. This is the target environment pending verification.

## Experiment results

| Model | Mean AP | AP standard deviation | Mean ROC AUC | Recall at top 5% |
| --- | ---: | ---: | ---: | ---: |
| M0 | 0.0428 | 0.0366 | 0.5000 | N/A |
| M1 | 0.7190 | 0.3310 | 0.9455 | 0.7071 |
| M2 | 0.7103 | 0.3061 | 0.9493 | 0.6913 |

All five validation folds had disjoint accounts and both classes. Positive counts ranged from 13 to 299 per fold. M2 improved AP in two folds and reduced mean AP by about 0.009. The benchmark gives no consistent evidence that the engineered features improve ranking. The original M2 artifact exercised all four raw-field transformations in replay. M1 scored higher on AP in this baseline comparison. [Per-fold metrics](experiment_output/fold_metrics.csv). [Slice metrics](experiment_output/slice_metrics.csv)

![Grouped benchmark results](experiment_output/benchmark_results.png)

The M2 replay produced 4,430 valid scores in input order and scored all eight affected sessions. The Windows run measured 91.6 sessions/s, 15.1 ms p95 scoring latency, and 144.1 MiB peak process memory. Replay labels remain unavailable. [Replay metrics](experiment_output/replay_metrics.json)

![Replay score distribution and affected sessions](experiment_output/replay_results.png)

## v2 - Data treatment trial

![Changes in AP and Recall at 5% relative to M2](data_research/treatment_comparison.png)

No treatment consistently improved both metrics across the three splits. We kept M2. [Full v2 research report](data_research.md)

## Account and time generalization

![Positive support and logistic regression regularization by split](generalization_results/generalization.png)

Balanced account folds contained 118 to 158 positives, compared with 13 to 299 originally. Inner-fold L2 selection improved AP and Recall@5% in all three protocols. On future sessions from unseen accounts, AP rose from 0.799 to 0.836. This is a same-dataset stress test. [Protocol and results](generalization.md)

## v2.1 - Account-grouped L2 selection

![v1 versus v2.1 mean AP and Recall at 5% across the same validation protocols](v21_results/regularization_comparison.png)

The artifact selects `C` by mean AP over three account-disjoint training folds, then refits M2 on all labelled sessions. The selected value was `C=0.1`. Nested evaluation improved mean AP and Recall@5% in all three protocols. On later sessions from unseen accounts, AP rose from 0.7987 to 0.8361, and Recall@5% rose from 78.67% to 81.83%.

Replay scored all 4,430 sessions in order, including all eight with field issues. These results support adopting v2.1 on this branch. Generalization to an independent dataset remains unverified. [Benchmark](v21_results/nested_summary.csv) ? [Replay checks](v21_results/replay_metrics.json)

## Reproduce the analysis

Run from the directory containing this report. Supply your copies of `sessions_train.csv` and `stream_sessions.csv` in `data/`, or pass `--data-dir PATH` to the data-dependent commands. The repository includes the trained artifact and aggregate results. Raw data and session-level outputs stay local.

```sh
python -m pip install -r requirements-experiments.txt
python eda.py
python eval.py benchmark
python eda.py --train M2 --select-c
python eval.py replay --output-dir v21_results
python generalization.py --output-dir v21_results
python visualize.py --v21-dir v21_results
```

The experiment was run on Windows with Python 3.13.3 using the pinned dependencies above. The planned clean Linux run has yet to be verified.
