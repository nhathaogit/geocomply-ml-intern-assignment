# Generalization across accounts and time

## Why group by account?

The deployment question is how well the model ranks sessions from unseen accounts. Treat an account as an indivisible group, keep its ID out of the predictors, and use the same held-out sessions to compare model settings within a protocol. A few accounts contribute most positive sessions, so ordinary stratification at the row level would test a different question. Account-disjoint validation follows the general principle of holding out whole clusters when measuring transfer to new groups. [Internal–external validation](https://doi.org/10.1002/sim.8981)

## Protocol

- **Original grouped:** Reproduce the five account-disjoint folds with seed 42.
- **Balanced grouped:** Keep accounts intact and allocate them greedily to balance both positive and negative session counts. This uses labels to design the split, so it describes performance on a deliberately balanced set of folds.
- **Forward + unseen account:** Hold out the last 20% of sessions by timestamp. Form account folds using early data only, train on earlier sessions from the other accounts, and evaluate later sessions from the held-out accounts. This tests both a later window and unseen accounts. It also reduces training size, so any change is a combined effect. [Grouped and temporal cross-validation](https://scikit-learn.org/1.6/modules/cross_validation.html)

## What logistic regression learns

M2 models log-odds as an intercept plus a weighted sum of the transformed inputs. The sigmoid preserves that ordering. L2 discourages large coefficient norms, which can reduce reliance on unstable feature effects. Strong shrinkage can also remove useful signal. Scikit-learn uses `C` as the inverse regularization strength. With `liblinear`, the intercept is regularized too. [LogisticRegression reference](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html)

Compare `C = 0.01, 0.1, 1, 10` with M2 features fixed. In a separate nested comparison, choose `C` by mean AP on three inner account folds formed only from the outer training partition. Fit preprocessing on the relevant training partition each time. Report AP, recall at the 5% review budget, Brier score, log loss and coefficient norm. Compare model settings within each protocol. AP across protocols also reflects differences in prevalence and the held-out population.

## Results

The original folds held out 13?299 positives. Balanced account folds held out 118?158, without account overlap. The forward split used an 18 October 2026 cutoff at 17:54 UTC and held out 15?36 positives per fold.

| Protocol | AP at C=1 | AP with inner selection | Recall@5% at C=1 | Recall@5% with inner selection |
| --- | ---: | ---: | ---: | ---: |
| Original grouped | 0.7103 | 0.7230 | 69.13% | 70.47% |
| Balanced grouped | 0.8183 | 0.8396 | 79.36% | 82.48% |
| Future + unseen account | 0.7987 | 0.8361 | 78.67% | 81.83% |

Inner selection improved both metrics relative to the fixed C=1 baseline within each tested protocol. All five forward folds selected C=0.1. On those same folds, mean coefficient norm fell from 4.56 to 3.02 and mean log loss from 0.0692 to 0.0546. Fixed C=0.1 reduced Recall@5% on the original grouped split, so the evidence favors selecting C inside grouped validation. The higher AP on balanced folds describes a different evaluation population.

![Positive support and regularization sensitivity](generalization_results/generalization.png)

[Per-fold metrics](generalization_results/fold_metrics.csv) ? [Fixed C summary](generalization_results/fixed_c_summary.csv) ? [Nested summary](generalization_results/nested_summary.csv)

**Decision:** Keep the current artifact and treat nested L2 selection as the candidate for an independent validation run. Use balanced account folds for a more even comparison, and retain the forward protocol as a separate stress test.

## Reproduce

```sh
python generalization.py --data-dir ../local-datasets
python visualize.py --generalization-dir generalization_results
```

The later window is drawn from the same synthetic dataset and was available during earlier exploratory work. It provides a stress test. An independent later dataset would be needed to confirm transfer.
