"""Test account partitioning and L2 shrinkage for logistic regression."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from model import make_model

ROOT = Path(__file__).resolve().parent
C_VALUES = (0.01, 0.1, 1.0, 10.0)
BUDGETS = (0.01, 0.05, 0.10)


def evaluate_fold(validation, fold, scores):
    labels = validation["label"].to_numpy()
    ranking = np.argsort(-scores, kind="stable")
    result = {
        "fold": fold, "accounts": validation["account_id"].nunique(),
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


def balanced_accounts(data, n_folds):
    counts = data.groupby("account_id")["label"].agg(["sum", "size"])
    counts["negative"] = counts["size"] - counts["sum"]
    class_counts = counts[["sum", "negative"]].astype(float)
    shares = class_counts / class_counts.sum()
    # Assign groups with the largest share of either class first.
    order = shares.max(axis=1).sort_values(ascending=False, kind="stable").index
    loads = np.zeros((n_folds, 2))
    group_counts = np.zeros(n_folds, dtype=int)
    assignment = {}
    for account in order:
        weight = shares.loc[account].to_numpy()
        increase = 2 * loads @ weight + weight @ weight
        fold = min(range(n_folds), key=lambda index: (increase[index], group_counts[index], index))
        loads[fold] += weight
        group_counts[fold] += 1
        assignment[account] = fold
    return assignment


def splits(data):
    original = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    yield "original", list(original.split(data, data["label"], data["account_id"]))
    assigned = data["account_id"].map(balanced_accounts(data, 5)).to_numpy()
    yield "balanced", [(np.flatnonzero(assigned != fold), np.flatnonzero(assigned == fold))
                       for fold in range(5)]

    timestamps = pd.to_datetime(data["event_ts"], format="ISO8601", utc=True, errors="raise")
    cutoff = timestamps.sort_values().iloc[int(len(timestamps) * 0.8)]
    early = (timestamps < cutoff).to_numpy()
    future_assignment = balanced_accounts(data.loc[early], 5)
    counts = np.bincount(list(future_assignment.values()), minlength=5)
    for account in sorted(set(data["account_id"]) - future_assignment.keys()):
        fold = int(counts.argmin())
        future_assignment[account] = fold
        counts[fold] += 1
    future = data["account_id"].map(future_assignment).to_numpy()
    print(f"Temporal cutoff: {cutoff.isoformat()}", flush=True)
    yield "forward_balanced", [
        (np.flatnonzero(early & (future != fold)), np.flatnonzero(~early & (future == fold)))
        for fold in range(5)
    ]


def verify_split(train, validation):
    if set(train["account_id"]) & set(validation["account_id"]):
        raise ValueError("An account appears on both sides of the split")
    if train["label"].nunique() != 2 or validation["label"].nunique() != 2:
        raise ValueError("Both sides of the split must contain both classes")


def fit_all(train, validation):
    verify_split(train, validation)
    pipeline = make_model()
    prep = pipeline.named_steps["columntransformer"]
    classifier = pipeline.named_steps["logisticregression"]
    labels = train["label"]
    x_train = prep.fit_transform(train, labels)
    x_validation = prep.transform(validation)
    for strength in C_VALUES:
        fitted = clone(classifier).set_params(C=strength).fit(x_train, labels)
        yield strength, fitted.predict_proba(x_validation)[:, 1], np.linalg.norm(fitted.coef_)


def inner_c_scores(train):
    assigned = train["account_id"].map(balanced_accounts(train, 3))
    ranking = {strength: [] for strength in C_VALUES}
    for fold in range(3):
        validation = train.loc[assigned.eq(fold)]
        training = train.loc[~assigned.eq(fold)]
        for strength, scores, _ in fit_all(training, validation):
            ranking[strength].append(average_precision_score(validation["label"], scores))
    return {strength: float(np.mean(scores)) for strength, scores in ranking.items()}


def choose_inner_c(train):
    means = inner_c_scores(train)
    return max(means, key=means.get)


def run(data_dir, output):
    data = pd.read_csv(data_dir / "sessions_train.csv")
    rows = []
    for protocol, partitions in splits(data):
        for fold, (train_ids, test_ids) in enumerate(partitions, 1):
            train, test = data.iloc[train_ids], data.iloc[test_ids]
            verify_split(train, test)
            selected = choose_inner_c(train)
            for strength, scores, norm in fit_all(train, test):
                labels = test["label"]
                metrics = evaluate_fold(test, fold, scores)
                rows.append({
                    "protocol": protocol, "C": strength, "inner_selected": strength == selected,
                    "train_sessions": len(train), "train_positives": int(train["label"].sum()),
                    "coefficient_l2_norm": norm, "brier": brier_score_loss(labels, scores),
                    "log_loss": log_loss(labels, scores),
                    **metrics,
                })
        print(f"Finished {protocol}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output / "fold_metrics.csv", index=False)
    measured = ["ap", "top_5_recall", "brier", "log_loss", "coefficient_l2_norm"]
    fixed = results.groupby(["protocol", "C"])[measured].mean()
    nested = results[results["inner_selected"]].groupby("protocol")[measured].mean()
    fixed.to_csv(output / "fixed_c_summary.csv")
    nested.to_csv(output / "nested_summary.csv")
    print(fixed.round(4).to_string())
    print(nested.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "v21")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
