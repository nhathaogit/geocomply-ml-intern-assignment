# GeoComply session risk scoring

This assignment trains a lightweight model to score suspicious sessions and replays sessions one at a time. The repository includes the fitted v2.1 artifact and aggregate experiment results. The assignment CSVs and per-session outputs are kept local.

## How to run

Use a POSIX shell with GNU Make, Python 3.13 with `venv` and `pip`, and internet access for dependency installation. Run these commands from a fresh checkout. Place your copy of the assignment's `stream_sessions.csv` in `data/` before replay.

```sh
git clone https://github.com/nhathaogit/geocomply-ml-intern-assignment.git
cd geocomply-ml-intern-assignment
make setup
make run
```

For data stored elsewhere, run `make run DATA_DIR=/path/to/your/csv-directory`. If your Python 3.13 executable is named differently, pass `PYTHON=python3` to `make setup`.

The command uses [the checked-in model](artifacts/model.joblib) and prints a JSON summary. With the supplied stream, expect **4,430 scores** in input order, **zero invalid scores** and **eight scored sessions with field issues**. Results are written to `runs/replay/scored_sessions.csv`, `replay_issues.csv` and `replay_metrics.json` in the same directory. The scorer uses CPU and loads the model once. Setup and replay were verified from a clean Ubuntu (WSL) checkout with Python 3.13.7.

On Windows PowerShell, the equivalent commands from the checkout are:

```powershell
py -3.13 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements-experiments.txt
& ./.venv/Scripts/python.exe eval.py replay --output-dir runs/replay
```

## Model and evaluation

Logistic regression uses numeric and categorical fields plus features derived from sensor JSON, permissions, UTC timestamps and client identifiers. Account and session IDs are excluded from model inputs. Validation keeps each account entirely on one side of a split. v2.1 selects L2 regularization by mean Average Precision (AP) across three inner account-grouped folds and refits using all labelled sessions. The exported artifact selected `C=0.1`.

On the original grouped split, nested selection raised mean AP from **0.7103 to 0.7230** and Recall@5% from **69.13% to 70.47%**. On later sessions from unseen accounts, AP rose from **0.7987 to 0.8361** and Recall@5% from **78.67% to 81.83%**. These are results from the supplied synthetic dataset. Performance on independent data remains uncertain, and the replay stream has no labels. [Comparison chart](v21_results/regularization_comparison.png) · [Full report](report.md)

## Replay design

```text
CSV replay -> shared preprocessing -> fitted model -> score CSV
                       |
                       +-> field issue log
```

A single worker preserves file order and limits in-flight work to one session. Recoverable field errors become missing inputs, and the worker logs the field and session ID. Model-load failures stop the run before scoring. If the worker falls behind, file replay slows with it. A sustained live stream would need a durable queue, lag monitoring and replay-safe output. The replay benchmark retains IDs and timing samples to verify coverage and compute latency percentiles.

## Retrain or benchmark

Place both `sessions_train.csv` and `stream_sessions.csv` in `data/`, then run:

```sh
make benchmark
make train
```

The benchmark writes metrics and figures to `runs/benchmark/` and `runs/v21/`. Training replaces the local artifact at `artifacts/model.joblib`. Set `ARTIFACT=runs/model.joblib` to save a separate candidate. The replay only needs `stream_sessions.csv`. [Assignment brief](ASSIGNMENT.md)
