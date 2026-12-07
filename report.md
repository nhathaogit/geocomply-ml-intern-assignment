# GeoComply Session Data Analysis

## Assignment requirements and proposed approach

| Requirement | Proposed approach |
| --- | --- |
| Train and evaluate a risk model | Use logistic regression with features from all four raw fields and select L2 strength by account-grouped validation. |
| Score a stream and recover from bad records | Replay the CSV in file order with a Python worker and write one risk score per session. |
| Make the submission reproducible | Include the trained artifact, pinned dependencies, a Makefile, and exact README commands. Verify from a fresh checkout without retraining. |

Submit a public GitHub repository with incremental commits. [Assignment brief](ASSIGNMENT.md)

## Data coverage

| Dataset | Sessions | Accounts | Labels |
| --- | ---: | ---: | --- |
| Training | 15,368 | 140 | 646 suspicious (4.20%) |
| Replay stream | 4,430 | 40 | Unavailable |

The datasets cover September and October 2026 UTC with no shared accounts or duplicate session IDs within either file. Valid replay timestamps are ordered.

![Class imbalance and missing values](eda_output/01_labels_and_missing.png)

Training has about 23 normal sessions per suspicious session. Sensor consistency is missing in about 4% of both sets. Battery level is missing in 6.54% of train and 7.38% of replay. Eight replay sessions have unexpected field issues, two each with blank timestamps, invalid JSON, blank handshake times, or non-numeric retry counts. [Data quality counts](eda_output/data_quality.csv)

![Numeric distributions](eda_output/02_numeric_distributions.png)

The clearest median differences between normal and suspicious training sessions are handshake time (58.06 vs. 221.11 ms), retry count (1 vs. 3), and sensor consistency (0.858 vs. 0.178).

![Categorical distributions](eda_output/03_categorical_distributions.png)

Wi-Fi usage drops from 59.80% in train to 56.55% in replay, while cellular rises from 31.55% to 35.12%. OS and build channel shares change less.

## Conclusions from data coverage

### 1. Method decisions

Use account-grouped cross-validation and report Average Precision against each fold's positive rate. Compare grouped L2 selection with fixed C=1 on identical validation folds. This estimates performance on unseen accounts within the observed period. Replay prediction quality remains unknown without labels.

### 2. Data handling decisions

Extract sensor statistics, permission counts and flags, UTC time features, and client version information. Share preprocessing between training and replay, and fit it within each training fold.

Replay in file order, log recoverable field errors, and pass affected fields through missing-value handling. Verify one finite score in [0, 1] for each of the 4,430 input IDs, including all eight affected sessions. If the model artifact cannot load, fail at startup with a clear error.

## Evaluation protocol

Compare the same logistic regression features with fixed `C=1` and with `C` selected by mean AP across three inner account-disjoint folds. Candidates are `0.01`, `0.1`, `1` and `10`. Preprocessing is fitted inside each training fold.

Evaluate on five original grouped folds, five folds balanced by account and label support, and a forward split that tests later sessions from unseen accounts. Forward account assignment uses only early labels. Balanced folds held out 118 to 158 positives, compared with 13 to 299 in the original split. Report AP, ROC AUC, recall at fixed review budgets, Brier score and log loss. [Validation and selection code](generalization.py)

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

A fresh Ubuntu (WSL) checkout using Python 3.13.7 completed `make setup` and `make run` with the pinned dependencies. The replay produced all 4,430 valid scores in input order and scored all eight affected sessions.

## v2.1 - Account-grouped L2 selection

![v1 versus v2.1 mean AP and Recall at 5% across the same validation protocols](v21_results/regularization_comparison.png)

The artifact selects `C` by mean AP over three account-disjoint training folds, then refits M2 on all labelled sessions. The selected value was `C=0.1`. Nested evaluation improved mean AP and Recall@5% in all three protocols. On later sessions from unseen accounts, AP rose from 0.7987 to 0.8361, and Recall@5% rose from 78.67% to 81.83%.

Replay scored all 4,430 sessions in order, including all eight with field issues. These results support using v2.1 as the final model. Generalization to an independent dataset remains unverified. [Benchmark](v21_results/nested_summary.csv). [Replay checks](v21_results/replay_metrics.json)

## Reproduce the analysis

Run from the directory containing this report. Supply your copies of `sessions_train.csv` and `stream_sessions.csv` in `data/`, or pass `--data-dir PATH` to the data-dependent commands. The repository includes the trained artifact and aggregate results. Raw data and session-level outputs stay local.

```sh
make setup
make run
make benchmark
make train
```

Run `make run` with the checked-in artifact. Use `make benchmark` for grouped validation and the comparison chart. Use `make train` to refit the artifact. See [README.md](README.md) for data inputs and platform-specific instructions.

The experiment was run on Windows with Python 3.13.3 using the pinned dependencies above. Setup and replay were also verified from a clean Ubuntu (WSL) checkout with Python 3.13.7.
