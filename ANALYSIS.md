# Results and Analysis: Student Risk Bayesian Network & Fairness Audit

## Setup and Scope
- **Dataset:** UCI Student Performance dataset (`n = 649` students; **15.4%** at risk, defined as final grade `G3 < 10` out of 20).
- **Prediction setting:** Pre-term early warning (no assessment grades used; `G1` is excluded by default).
- **Validation & operating point:** 5-fold stratified cross-validation (`seed = 0`), Dirichlet prior weight `alpha = 3.0`, and per-model probability thresholds set to achieve **0.750 out-of-fold recall**.
- **Models compared:** `unaware` (excludes `sex`, `address`, `parent_edu`), `aware` (includes those three directly as parents of `risk`), `naive_bayes` (`risk` as sole parent of all features), and `logreg_unaware` (one-hot logistic regression on the `unaware` features).

## Predictive Performance (Out-of-Fold at Recall = 0.750)
| Model | Uses Protected | AUC | Avg Precision | Brier | Threshold | Precision | Flag Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `naive_bayes` | Yes | 0.792 | 0.429 | 0.118 | 0.115 | 0.332 | 0.348 |
| `logreg_unaware` | No | 0.768 | 0.423 | 0.111 | 0.097 | 0.253 | 0.458 |
| `aware` | Yes | 0.741 | 0.375 | 0.126 | 0.065 | 0.250 | 0.462 |
| `unaware` | No | 0.725 | 0.367 | 0.112 | 0.082 | 0.220 | 0.525 |

**Key takeaways:**
- **Ranking vs. probability calibration:** `naive_bayes` achieves the highest AUC (`0.792`) and precision (`0.332`) while flagging `34.8%` of students to reach `75%` recall. `logreg_unaware` is the strongest unaware model (`AUC = 0.768`, `Brier = 0.111`).
- **Cost of `aware` parameterization:** Adding protected parents directly to `risk` gives a modest AUC lift over `unaware` (`0.741` vs. `0.725`) but degrades probability calibration (`Brier = 0.126` vs. `0.112`) due to sparse cells across ~100 positive cases.
- **Pre-term screening trade-off:** Without exam grades, catching 75% of at-risk students requires flagging roughly 35% to 53% of the cohort.

## Fairness Audit & Counterfactual Sensitivity
- **Unawareness does not eliminate disparities:** `unaware` still shows a significant `flag_rate_gap` of `0.161` on `sex` (`chance = 0.033`, `p = 0.001`) and `fpr_gap` of `0.178` (`chance = 0.036`, `p = 0.001`) because non-protected features correlate with group membership.
- **Largest gaps in `naive_bayes`:** On `parent_edu`, `naive_bayes` reaches a `flag_rate_gap` of `0.412` (`chance = 0.057`, `p = 0.001`), `fpr_gap` of `0.354` (`p = 0.001`), and `equalized_odds_gap` of `0.414` (`p = 0.006`).
- **Counterfactual flips:** Holding other variables fixed and varying one protected attribute causes large decision flip rates in `aware`—up to `0.475` for `sex` (`mean_shift = 0.135`, `max_shift = 0.697`) and `0.438` for `address` (`mean_shift = 0.145`)—compared with `0.080` (`sex`) and `0.125` (`address`) in `naive_bayes`.

## Exact vs. Sampling Inference
- **Likelihood weighting** maintains high efficiency (~`0.932` to `0.952`) across 2 to 8 evidence variables and reaches `mean_abs_error <= 0.001` at `100,000` samples.
- **Rejection sampling** drops to `0.002` efficiency with 8 evidence variables and `0.021` mean absolute error even at `100,000` samples (and fails on small sample budgets when evidence is restrictive).

## Limitations
- Permutation `p`-values across multiple models, attributes, and metrics are uncorrected, and smaller subgroups have higher chance variance.
- Thresholds are selected on out-of-fold predictions rather than a nested split, so thresholded precision and flag rates are slightly optimistic.
- This analysis is observational and for decision-support exploration only, not causal inference or automated student classification.