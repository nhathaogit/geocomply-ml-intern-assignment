"""Compare data treatments with identical logistic regression and grouped folds."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from eval import evaluate_fold
from model import DATA_TREATMENTS, make_model

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 17, 73)
METRICS = ["ap", "roc_auc", "top_5_precision", "top_5_recall"]


def account_weights(train):
    positive = train["label"].eq(1)
    weights = pd.Series(1.0, index=train.index)
    counts = train.loc[positive].groupby("account_id")["label"].transform("size")
    positive_weights = 1 / counts.pow(0.5)
    weights.loc[positive] = positive_weights / positive_weights.mean()
    return weights.to_numpy()


def run(data_dir, output_dir):
    data = pd.read_csv(data_dir / "sessions_train.csv")
    labels = data["label"]
    groups = data["account_id"]
    candidates = [("M1", "M1", None), ("M2", "M2", None)]
    candidates += [(treatment, "M2", treatment) for treatment in DATA_TREATMENTS]
    candidates.append(("account_weights", "M2", None))
    rows = []
    for seed in SEEDS:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train, validation) in enumerate(splitter.split(data, labels, groups), 1):
            held_out = data.iloc[validation]
            if set(groups.iloc[train]) & set(groups.iloc[validation]) or held_out["label"].nunique() != 2:
                raise ValueError(f"Invalid split: seed {seed}, fold {fold}")
            training = data.iloc[train]
            weights = account_weights(training)
            for name, model, treatment in candidates:
                pipeline = make_model(model, treatment)
                options = {"logisticregression__sample_weight": weights} if name == "account_weights" else {}
                pipeline.fit(training, training["label"], **options)
                scores = pipeline.predict_proba(held_out)[:, 1]
                rows.append({"seed": seed} | evaluate_fold(held_out, fold, name, scores))
        print(f"Finished seed {seed}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "fold_metrics.csv", index=False)
    seed_summary = results.groupby(["seed", "model"])[METRICS].mean()
    seed_summary.to_csv(output_dir / "seed_metrics.csv")
    baseline = results.loc[results["model"].eq("M2")].set_index(["seed", "fold"])[METRICS]
    comparisons = results.join(baseline.add_suffix("_baseline"), on=["seed", "fold"],
                               validate="many_to_one")
    differences = {metric: comparisons[metric] - comparisons[f"{metric}_baseline"]
                   for metric in METRICS}
    paired = comparisons[["seed", "fold", "model"]].assign(**differences)
    paired.to_csv(output_dir / "paired_vs_m2.csv", index=False)
    print(seed_summary.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data_research")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
