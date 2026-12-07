"""Score an input stream and verify replay coverage."""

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

from model import finite_number, parse_sensors

ROOT = Path(__file__).resolve().parent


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
    parser.add_argument("mode", choices=["replay"], nargs="?", default="replay")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "replay")
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.joblib")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    replay(args.data_dir, args.output_dir, args.artifact)


if __name__ == "__main__":
    main()
