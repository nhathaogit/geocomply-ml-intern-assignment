# GeoComply session risk scoring

Read the [report](report.md) for the data analysis, feature engineering, account-grouped validation, L2 regularization selection, and interpretation of the results. The [v1 vs. v2.1 chart](v21_results/regularization_comparison.png) shows the main comparison.

## How to reproduce the results

**Prerequisites:** Git, a POSIX shell, GNU Make, and Python 3.13 with `venv` and `pip`. Dependency installation requires internet access. Setup and replay were verified from a clean Ubuntu (WSL) checkout with Python 3.13.7.

### 1. Clone and set up

```sh
git clone https://github.com/nhathaogit/geocomply-ml-intern-assignment.git
cd geocomply-ml-intern-assignment
make setup
```

Place the assignment's `sessions_train.csv` and `stream_sessions.csv` in `data/`. Both files are kept out of Git. To use another directory, pass `DATA_DIR=/path/to/csvs` to the Make target. If `python3` points to Python 3.13 on your system, you can run `make setup PYTHON=python3`.

### 2. Reproduce the benchmark and comparison chart

```sh
make benchmark
```

This runs `generalization.py` and `visualize.py` using `sessions_train.csv`. It compares M2 with fixed `C=1` against nested account-grouped L2 selection on the same outer folds.

- `runs/v21/fold_metrics.csv` contains the per-fold results.
- `runs/v21/fixed_c_summary.csv` and `runs/v21/nested_summary.csv` contain the aggregate metrics.
- `runs/v21/regularization_comparison.png` shows v1 and v2.1 side by side.

On later sessions from unseen accounts, the reference AP is **0.7987 vs. 0.8361**, and Recall@5% is **78.67% vs. 81.83%**. [Reference metrics](v21_results/nested_summary.csv)

### 3. Reproduce the replay

```sh
make run
```

Replay only needs `stream_sessions.csv`. It loads the [checked-in artifact](artifacts/model.joblib) once, scores one session at a time in file order, and logs recoverable field errors. A model-load failure stops the run before scoring.

Expect **4,430 scores in order**, **zero invalid scores**, and scores for **all eight affected sessions**. The JSON summary is printed and saved to `runs/replay/replay_metrics.json`. The same directory contains `scored_sessions.csv` and `replay_issues.csv`. The stream is unlabelled. [Reference replay checks](v21_results/replay_metrics.json)

### 4. Rebuild the artifact (optional)

```sh
make train ARTIFACT=runs/model.joblib
make run ARTIFACT=runs/model.joblib
```

This calls `eda.py --train`. It selects `C` using grouped validation, refits on all labelled sessions, and saves a separate artifact. The reference training run selected `C=0.1`. Run `.venv/bin/python eda.py --output-dir runs/eda` to reproduce the data coverage plots.

## PowerShell equivalents

Run these commands from the checkout after placing the CSVs in `data/`.

```powershell
py -3.13 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements-experiments.txt
& ./.venv/Scripts/python.exe generalization.py --output-dir runs/v21
& ./.venv/Scripts/python.exe visualize.py --v21-dir runs/v21
& ./.venv/Scripts/python.exe eval.py replay --output-dir runs/replay
```
