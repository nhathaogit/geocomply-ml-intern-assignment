"""Explore the GeoComply session CSVs without modifying the source data."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CATEGORICAL = ["connection_type", "os_family", "app_build_channel"]
EXAMPLES = ["handshake_ms", "retry_count", "sensor_consistency", "session_duration_s",
            "visible_network_count", "battery_level"]
BLUE, ORANGE = "#33658a", "#db6d37"


def sensor_count(value):
    try:
        payload = json.loads(value)
    except (TypeError, ValueError):
        return np.nan
    return len(payload) if isinstance(payload, dict) else np.nan


def profile(frame, name, numeric):
    timestamps = pd.to_datetime(frame["event_ts"], format="ISO8601", utc=True, errors="coerce")
    counts = frame["sensor_payload"].map(sensor_count)
    converted = frame[numeric].apply(pd.to_numeric, errors="coerce")
    invalid_numeric = frame[numeric].notna() & converted.isna()
    invalid = invalid_numeric.copy()
    invalid["event_ts"] = frame["event_ts"].notna() & timestamps.isna()
    invalid["sensor_payload"] = frame["sensor_payload"].notna() & counts.isna()
    summary = pd.DataFrame({
        "dataset": name,
        "column": frame.columns,
        "missing": frame.isna().sum().to_numpy(),
        "invalid_nonmissing": invalid.sum().reindex(frame.columns, fill_value=0).to_numpy(),
    })
    summary["missing_pct"] = 100 * summary["missing"] / len(frame)
    print(f"\n{name}: {len(frame):,} rows, {len(frame.columns)} columns, "
          f"{frame['account_id'].nunique()} accounts, "
          f"{frame['session_id'].duplicated().sum()} duplicate session IDs")
    print(f"UTC dates: {timestamps.min()} to {timestamps.max()}; "
          f"ordered valid timestamps: {timestamps.dropna().is_monotonic_increasing}")
    unexpected_missing = frame[["event_ts", "sensor_payload", "handshake_ms"]].isna().any(axis=1)
    print(f"Rows with malformed or unexpectedly missing fields: "
          f"{(invalid.any(axis=1) | unexpected_missing).sum()}")
    print(summary.loc[(summary["missing"] + summary["invalid_nonmissing"]) > 0].to_string(index=False))
    permissions = frame["granted_permissions"].fillna("").map(
        lambda value: len({token.strip().lower() for token in value.split(";") if token.strip()})
    )
    print(f"Median sensors: {counts.median():g}; median unique permissions: {permissions.median():g}")
    return summary, converted


def save(fig, output, filename):
    fig.savefig(output / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_quality(train, quality, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    counts = train["label"].value_counts().reindex([0, 1], fill_value=0)
    bars = axes[0].bar(["Normal (0)", "Suspicious (1)"], counts, color=[BLUE, ORANGE])
    axes[0].bar_label(bars, labels=[f"{n:,} ({n / len(train):.2%})" for n in counts], padding=5)
    axes[0].set(title="Training class imbalance", ylabel="Sessions", ylim=(0, counts.max() * 1.15))

    missing = quality.pivot(index="column", columns="dataset", values="missing_pct")
    missing = missing.loc[missing.fillna(0).gt(0).any(axis=1)].fillna(0)
    missing[["train", "stream"]].plot.barh(ax=axes[1], color=[BLUE, ORANGE])
    axes[1].set(title="Missing values by dataset", xlabel="% of sessions", ylabel="")
    save(fig, output, "01_labels_and_missing.png")


def plot_numeric(train, train_numeric, stream_numeric, output):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for column, ax in zip(EXAMPLES, axes.flat):
        bins = np.histogram_bin_edges(
            pd.concat([train_numeric[column], stream_numeric[column]]).dropna(), bins=25
        )
        groups = [
            ("Train normal", train_numeric.loc[train["label"].eq(0), column], BLUE),
            ("Train suspicious", train_numeric.loc[train["label"].eq(1), column], ORANGE),
            ("Stream (unlabelled)", stream_numeric[column], "#46846d"),
        ]
        for label, values, color in groups:
            counts, _ = np.histogram(values.dropna(), bins=bins)
            if counts.sum():
                ax.stairs(100 * counts / counts.sum(), bins, label=label, color=color, linewidth=1.8)
        ax.set(title=column, ylabel="% within group")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Numeric distributions on common bins")
    save(fig, output, "02_numeric_distributions.png")


def plot_categorical(train, stream, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for column, ax in zip(CATEGORICAL, axes):
        shares = pd.concat({
            "train": train[column].fillna("(missing)").value_counts(normalize=True),
            "stream": stream[column].fillna("(missing)").value_counts(normalize=True),
        }, axis=1).fillna(0)
        (100 * shares).plot.bar(ax=ax, color=[BLUE, ORANGE], rot=25)
        ax.set(title=column, ylabel="% of sessions")
    save(fig, output, "03_categorical_distributions.png")


def train_model(data_dir, artifact, name, treatment=None, select_c=False):
    from time import perf_counter

    from joblib import dump

    from model import make_model

    train = pd.read_csv(data_dir / "sessions_train.csv")
    start = perf_counter()
    pipeline = make_model(name, treatment)
    configuration = f"{name}+{treatment}" if treatment else name
    selection = {}
    if select_c:
        from generalization import inner_c_scores

        selection = inner_c_scores(train)
        strength = max(selection, key=selection.get)
        pipeline.set_params(logisticregression__C=strength)
        configuration = "M2-v2.1"
        print(f"Grouped validation AP by C: {selection}", flush=True)
        print(f"Selected C={strength:g}", flush=True)
    pipeline.fit(train, train["label"])
    elapsed = perf_counter() - start
    artifact.parent.mkdir(parents=True, exist_ok=True)
    dump({
        "configuration": configuration, "pipeline": pipeline, "train_seconds": elapsed,
        "C": pipeline.named_steps["logisticregression"].C, "selection_ap": selection,
    }, artifact)
    print(f"Trained {configuration} on {len(train):,} sessions in {elapsed:.2f}s. Saved {artifact}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "eda_output")
    parser.add_argument("--train", choices=["M1", "M2"], help="Fit and export a model")
    parser.add_argument("--treatment", choices=["log", "missing", "spline", "combined"],
                        help="Apply a research data treatment during training")
    parser.add_argument("--select-c", action="store_true",
                        help="Select M2 L2 regularization using three account-disjoint folds")
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "model.joblib")
    args = parser.parse_args()
    if args.select_c and (args.train != "M2" or args.treatment):
        parser.error("--select-c requires --train M2 without --treatment")
    if args.train:
        train_model(args.data_dir, args.artifact, args.train, args.treatment, args.select_c)
        return
    if args.treatment:
        parser.error("--treatment requires --train")
    train = pd.read_csv(args.data_dir / "sessions_train.csv")
    stream = pd.read_csv(args.data_dir / "stream_sessions.csv")
    numeric = train.drop(columns="label").select_dtypes(include="number").columns.tolist()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_quality, train_numeric = profile(train, "train", numeric)
    stream_quality, stream_numeric = profile(stream, "stream", numeric)
    quality = pd.concat([train_quality, stream_quality], ignore_index=True)
    quality.to_csv(args.output_dir / "data_quality.csv", index=False)
    grouped = train.groupby("account_id")["label"].agg(sessions="size", suspicious="sum")
    grouped.to_csv(args.output_dir / "train_by_account.csv")
    overlap = set(train["account_id"].dropna()) & set(stream["account_id"].dropna())
    print(f"\nOverlapping accounts: {len(overlap)}")
    print(f"Suspicious rate: {train['label'].mean():.2%}; "
          f"accounts with positive labels: {grouped['suspicious'].gt(0).sum()}/{len(grouped)}")
    print("\nSelected feature medians:")
    print(pd.DataFrame({
        "train_normal": train_numeric.loc[train["label"].eq(0), EXAMPLES].median(),
        "train_suspicious": train_numeric.loc[train["label"].eq(1), EXAMPLES].median(),
        "stream": stream_numeric[EXAMPLES].median(),
    }).to_string())
    print("\nCategorical shares (%):")
    for column in CATEGORICAL:
        print((100 * pd.concat({
            "train": train[column].value_counts(normalize=True),
            "stream": stream[column].value_counts(normalize=True),
        }, axis=1)).round(2).to_string())
    plot_quality(train, quality, args.output_dir)
    plot_numeric(train, train_numeric, stream_numeric, args.output_dir)
    plot_categorical(train, stream, args.output_dir)
    print(f"\nSaved EDA outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
