"""Plot the final grouped regularization benchmark."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def regularization_chart(directory):
    folds = pd.read_csv(directory / "fold_metrics.csv")
    metrics = ["ap", "top_5_recall"]
    protocols = ["original", "balanced", "forward_balanced"]
    labels = ["Original\naccount folds", "Balanced\naccount folds", "Later sessions\nfrom new accounts"]
    baseline = folds.loc[folds["C"].eq(1)].groupby("protocol")[metrics].mean().loc[protocols]
    tuned = folds.loc[folds["inner_selected"]].groupby("protocol")[metrics].mean().loc[protocols]

    positions = np.arange(len(protocols))
    width = .31
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, metric, title in zip(axes, metrics, ["Average Precision (AP)", "Recall at top 5%"]):
        old = baseline[metric] * 100
        new = tuned[metric] * 100
        first = ax.bar(positions - width / 2, old, width, color="#a5b2bf", label="v1 (fixed C)")
        second = ax.bar(positions + width / 2, new, width, color="#137b64",
                        label="v2.1 (grouped selection)")
        ax.bar_label(first, fmt="%.2f", padding=3, fontsize=9)
        ax.bar_label(second, fmt="%.2f", padding=3, fontsize=9, fontweight="bold")
        for x, before, after in zip(positions, old, new):
            ax.text(x, max(before, after) + 7, f"{after - before:+.2f} pp",
                    ha="center", color="#11634f", fontweight="bold")
        ax.set(title=title, ylabel="Percent", ylim=(0, 100), xticks=positions, xticklabels=labels)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("v2.1 improved mean AP and Recall@5% across all three protocols",
                 fontsize=14, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=2, frameon=False)
    fig.savefig(directory / "regularization_comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v21-dir", type=Path, default=ROOT / "v21_results")
    args = parser.parse_args()
    regularization_chart(args.v21_dir)


if __name__ == "__main__":
    main()
