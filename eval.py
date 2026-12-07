"""Evaluate fixed account-grouped folds, or verify a fitted model on replay."""

import argparse
import csv
import json
import math
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from model import MODELS, finite_number, make_model, parse_sensors

ROOT = Path(__file__).resolve().parent
BUDGETS = (0.01, 0.05, 0.10)


def evaluate_fold(validation, fold, name, scores):
    labels = validation["label"].to_numpy()
    ranking = np.argsort(-scores, kind="stable")
    result = {
        "fold": fold, "model": name, "accounts": validation["account_id"].nunique(),
        "sessions": len(labels), "positives": labels.sum(), "prevalence": labels.mean(),
        "ap": average_precision_score(labels, scores), "roc_auc": roc_auc_score(labels, scores),
    }
    for budget in BUDGETS:
        prefix = f"top_{int(budget * 100)}"
        alerts = math.ceil(len(labels) * budget)
        true_positives = labels[ranking[:alerts]].sum()
        result.update({f"{prefix}_alerts": alerts, f"{prefix}_positives_found": true_positives,
                       f"{prefix}_precision": true_positives / alerts,
                       f"{prefix}_recall": true_positives / labels.sum()})
    return result


def evaluate_slices(predictions):
    rows = []
    for (fold, name), part in predictions.groupby(["fold", "model"]):
        for feature in ("connection_type", "routinely_missing"):
            for value, group in part.groupby(feature, dropna=False):
                labels = group["label"]
                rows.append({
                    "fold": fold, "model": name, "feature": feature, "value": value,
                    "sessions": len(group), "positives": labels.sum(),
                    "prevalence": labels.mean(), "low_positive_support": labels.sum() < 10,
                    "ap": average_precision_score(labels, group["score"])
                    if labels.nunique() == 2 else np.nan,
                })
    return pd.DataFrame(rows)


def benchmark(data_dir, output):
    data = pd.read_csv(data_dir / "sessions_train.csv")
    labels, groups = data["label"], data["account_id"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds, metrics, predictions = [], [], []
    for fold, (train, validation) in enumerate(splitter.split(data, labels, groups), 1):
        if set(groups.iloc[train]) & set(groups.iloc[validation]) or labels.iloc[validation].nunique() != 2:
            raise ValueError(f"Invalid account or label coverage in fold {fold}")
        held_out = data.iloc[validation]
        assignments = held_out[["session_id", "account_id", "label"]].assign(fold=fold)
        folds.append(assignments)
        for name in ("M0", *MODELS):
            start = perf_counter()
            if name == "M0":
                scores = np.full(len(validation), labels.iloc[train].mean())
            else:
                pipeline = make_model(name)
                pipeline.fit(data.iloc[train], labels.iloc[train])
                scores = pipeline.predict_proba(held_out)[:, 1]
            elapsed = perf_counter() - start
            metrics.append(evaluate_fold(held_out, fold, name, scores) | {"fit_and_score_seconds": elapsed})
            predictions.append(assignments.assign(
                model=name, score=scores, connection_type=held_out["connection_type"],
                routinely_missing=held_out[["sensor_consistency", "battery_level"]].isna().any(axis=1),
            ))
        print(f"Fold {fold}: {len(validation):,} sessions, {labels.iloc[validation].sum()} positives")

    assignments = pd.concat(folds).sort_index()
    if len(assignments) != len(data) or not assignments["session_id"].is_unique:
        raise ValueError("Fold assignments must cover each input session exactly once")
    assignments.to_csv(output / "fold_assignments.csv", index=False)
    results = pd.DataFrame(metrics)
    results.to_csv(output / "fold_metrics.csv", index=False)
    oof = pd.concat(predictions, ignore_index=True)
    oof.to_csv(output / "oof_predictions.csv", index=False)
    evaluate_slices(oof).to_csv(output / "slice_metrics.csv", index=False)
    measured = ["ap", "roc_auc", *(f"top_{int(b * 100)}_{m}"
                                    for b in BUDGETS for m in ("precision", "recall"))]
    summary = results.groupby("model")[measured].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(output / "benchmark_summary.csv")
    paired = results.pivot(index="fold", columns="model", values=["ap", "top_5_recall"])
    (paired.xs("M2", axis=1, level="model") - paired.xs("M1", axis=1, level="model")).to_csv(
        output / "paired_differences.csv"
    )
    print(summary[["ap_mean", "ap_std", "roc_auc_mean", "top_5_recall_mean"]].round(4))


def peak_memory_mib():
    if os.name != "nt":
        import resource

        scale = 1024 ** 2 if platform.system() == "Darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale

    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    current_process = ctypes.windll.kernel32.GetCurrentProcess
    current_process.restype = wintypes.HANDLE
    memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    memory_info.restype = wintypes.BOOL
    if not memory_info(current_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.PeakWorkingSetSize / 1024 ** 2


def replay(data_dir, output, artifact):
    start = perf_counter()
    try:
        model = load(artifact)
    except Exception as error:
        raise SystemExit(f"Could not load model artifact {artifact}: {error}") from error
    load_seconds = perf_counter() - start
    latencies, input_ids, affected_ids = [], [], set()
    start = perf_counter()
    with (data_dir / "stream_sessions.csv").open(encoding="utf-8-sig", newline="") as source, \
            (output / "scored_sessions.csv").open("w", encoding="utf-8", newline="") as scores, \
            (output / "replay_issues.csv").open("w", encoding="utf-8", newline="") as issues:
        writer = csv.writer(scores)
        issue_writer = csv.writer(issues)
        writer.writerow(["session_id", "risk_score"])
        issue_writer.writerow(["session_id", "field"])
        for record in csv.DictReader(source):
            session = record["session_id"]
            input_ids.append(session)
            fields = {
                "event_ts": pd.isna(pd.to_datetime(record["event_ts"], format="ISO8601", utc=True, errors="coerce")),
                "sensor_payload": parse_sensors(record["sensor_payload"]) is None,
                "handshake_ms": not math.isfinite(finite_number(record["handshake_ms"])),
                "retry_count": not math.isfinite(finite_number(record["retry_count"])),
            }
            for field, has_error in fields.items():
                if has_error:
                    affected_ids.add(session)
                    issue_writer.writerow([session, field])
            score_start = perf_counter()
            frame = pd.DataFrame([{field: value if value else np.nan for field, value in record.items()}])
            score = float(model["pipeline"].predict_proba(frame)[0, 1])
            latencies.append((perf_counter() - score_start) * 1000)
            writer.writerow([session, score])
    elapsed = perf_counter() - start
    scored = pd.read_csv(output / "scored_sessions.csv", dtype={"session_id": str})
    stats = {
        "model": model["configuration"], "input_sessions": len(input_ids), "scored_sessions": len(scored),
        "duplicate_ids": int(scored["session_id"].duplicated().sum()),
        "input_order_matches": scored["session_id"].tolist() == input_ids,
        "invalid_scores": int((~scored["risk_score"].between(0, 1)).sum()),
        "affected_sessions": len(affected_ids),
        "affected_sessions_scored": len(affected_ids & set(scored["session_id"])),
        "model_load_seconds": load_seconds, "replay_seconds": elapsed,
        "peak_process_memory_mib": peak_memory_mib(), "platform": platform.platform(),
        "python": platform.python_version(), "logical_cpu_count": os.cpu_count(),
        "sessions_per_second": len(scored) / elapsed,
        "scoring_p50_ms": float(np.percentile(latencies, 50)),
        "scoring_p95_ms": float(np.percentile(latencies, 95)),
    }
    (output / "replay_metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))
    if (not stats["input_order_matches"] or stats["duplicate_ids"] or stats["invalid_scores"]
            or stats["affected_sessions_scored"] != stats["affected_sessions"]):
        raise SystemExit("Replay validation failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["benchmark", "replay"], nargs="?", default="benchmark")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiment_output")
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.joblib")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "replay":
        replay(args.data_dir, args.output_dir, args.artifact)
    else:
        benchmark(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
