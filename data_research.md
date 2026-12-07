# Data treatment experiments

## Question and evidence

Can a change to the inputs or training weights improve session risk ranking while keeping the logistic regression classifier fixed?

The original M2 missed seven of the thirteen positive sessions in seed 42, fold 5, at the 5% review budget. The missed positives had shorter median handshakes (92.79 vs. 146.00 ms) and higher median sensor consistency (0.722 vs. 0.436) than the detected positives. Five accounts contribute 509 of the 646 positive training sessions. These are exploratory observations from the supplied data.

## Protocol

Retain the original seed 42 and repeat the same five account-disjoint folds with seeds 17 and 73. Each candidate uses identical folds within a seed. Fit all data-dependent transformations and weights on the training partition. Compare mean AP, recall at the 5% review budget, and paired changes from M2. Repeating grouped splits probes sensitivity to the validation partition. The repeats reuse the same dataset. [Grouped validation methodology](https://doi.org/10.1111/ecog.02881) · [scikit-learn group splitter](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

| Candidate | Change from M2 |
| --- | --- |
| Log | Apply log1p to handshake time, session duration and step ratio. |
| Missing flags | Add an indicator for missing sensor consistency and battery level. |
| Splines | Add low-degree spline bases for handshake time, retry count and sensor consistency. Quantile knots come from the training fold. |
| Combined | Apply log features, missing flags and splines together. |
| Account weights | Weight positive training sessions by the inverse square root of their account's positive count. Normalize positive weights to mean one and keep negative weights at one. |

Log and spline transforms test whether different numeric representations improve a linear classifier. Missing flags distinguish an imputed median from a measured median. Account weights test whether less concentrated positive training influence improves ranking. The original class counts are retained. Published logistic regression simulations in a different domain found that indiscriminate resampling can harm calibration without improving discrimination, so resampling was not the first intervention here. [scikit-learn preprocessing](https://scikit-learn.org/1.6/modules/preprocessing.html) · [Missing indicators](https://scikit-learn.org/1.6/modules/generated/sklearn.impute.MissingIndicator.html) · [Van den Goorbergh et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9382395/)

## Results and decision

| Candidate | Mean AP across seeds | Mean Recall@5% across seeds |
| --- | ---: | ---: |
| M1 | 0.6727 | 64.46% |
| M2 | 0.6821 | 67.97% |
| log | 0.6756 | 66.10% |
| missing | 0.6860 | 66.91% |
| spline | 0.6834 | 66.10% |
| combined | 0.6871 | 66.35% |
| account_weights | 0.6705 | 66.28% |

Missing flags and the combined treatment slightly improved average AP, but each lowered Recall@5% in two or more seeds. Account weighting lowered both metrics on average. Keep M2 as the current candidate because none of the treatments delivered a consistent gain across the primary metric and review budget. Seed 42 and its weakest fold were inspected before designing the variants. These repeated splits are exploratory, and a fresh account-disjoint test is needed to confirm any gain.

A separate spline replay generated all 4,430 valid scores in input order, including all eight records with field issues. Replay verifies compatibility with the data pipeline. It has no labels for measuring ranking quality.

![Paired changes by split seed](data_research/treatment_comparison.png)

[Fold metrics](data_research/fold_metrics.csv) ? [Seed summaries](data_research/seed_metrics.csv) ? [Paired differences](data_research/paired_vs_m2.csv)

## Reproduce

From the repository directory, with the pinned experiment environment installed and local CSVs available:

```sh
python research_data.py --data-dir ../local-datasets
python visualize.py --research-dir data_research
```

AI-assisted research and coding tools were used. The articles motivated the experiment design. The supplied dataset determines the measured results.
