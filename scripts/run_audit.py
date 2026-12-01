#!/usr/bin/env python
"""End-to-end experiment: cross-validated performance, fairness audit,
counterfactual test, Markov blankets and the sampling study.

    python scripts/run_audit.py                      # downloads the UCI data
    python scripts/run_audit.py --csv student-por.csv
    python scripts/run_audit.py --include-g1         # warning after the first assessment
    python scripts/run_audit.py --synthetic --out results_synthetic   # smoke test only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from student_risk.data import PROTECTED, labels, make_dataset
from student_risk.fairness import (
    choose_threshold,
    counterfactual_shift,
    decision_flip_rate,
    group_metrics,
    permutation_gap_test,
)
from student_risk.inference import exact_query, likelihood_weighting, predict_proba, rejection_sampling
from student_risk.plots import plot_group_rates, plot_roc, plot_sampling
from student_risk.structures import VARIANTS, make_net

MODELS = list(VARIANTS) + ["logreg_unaware"]
USES_PROTECTED = {"unaware": "no", "aware": "yes", "naive_bayes": "yes", "logreg_unaware": "no"}
GAP_METRICS = ["flag_rate_gap", "tpr_gap", "fpr_gap", "equalized_odds_gap", "calibration_gap"]
MAX_FAILURE_RATE = 0.2  # sampling errors are hidden when more runs than this found no usable sample


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="path to student-por.csv instead of downloading")
    ap.add_argument("--synthetic", action="store_true", help="use fake data (smoke test only)")
    ap.add_argument("--include-g1", action="store_true", help="add the first-period grade as a feature")
    ap.add_argument("--alpha", type=float, default=3.0, help="Dirichlet prior weight for CPTs")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-recall", type=float, default=0.75, help="operating point: catch this share of at-risk students")
    ap.add_argument("--n-perm", type=int, default=1000, help="label shuffles for the fairness-gap permutation tests")
    ap.add_argument("--sampling-students", type=int, default=20)
    ap.add_argument("--max-samples", type=int, default=100_000)
    ap.add_argument("--cache-dir", default="data/raw")
    ap.add_argument("--out", default="results")
    return ap.parse_args()


def cross_validated_predictions(data, y, args):
    """Out-of-fold P(at_risk) for every model, so no student is scored by a model that saw them."""
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    features = [c for c in data.columns if c not in PROTECTED and c != "risk"]
    oof = {name: np.zeros(len(data)) for name in MODELS}
    for train_idx, test_idx in skf.split(data, y):
        train, test = data.iloc[train_idx], data.iloc[test_idx]
        for name in VARIANTS:
            net = make_net(name, args.include_g1).fit(train, alpha=args.alpha)
            oof[name][test_idx] = predict_proba(net, test)
        clf = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=1000))
        clf.fit(train[features], y[train_idx])
        oof["logreg_unaware"][test_idx] = clf.predict_proba(test[features])[:, 1]
    return oof


def performance_table(y, oof, thresholds):
    rows = []
    for name, p in oof.items():
        flag = p >= thresholds[name]
        rows.append(
            {
                "model": name,
                "uses_protected": USES_PROTECTED[name],
                "auc": roc_auc_score(y, p),
                "avg_precision": average_precision_score(y, p),
                "brier": brier_score_loss(y, p),
                "threshold": thresholds[name],
                "recall": recall_score(y, flag),
                "precision": precision_score(y, flag, zero_division=0),
                "flag_rate": flag.mean(),
            }
        )
    return pd.DataFrame(rows)


def fairness_audit(data, y, oof, thresholds, args):
    group_frames, gap_rows = [], []
    for name in MODELS:
        for attr in PROTECTED:
            groups = data[attr].to_numpy()
            gm = group_metrics(y, oof[name], groups, thresholds[name])
            gm.insert(0, "attribute", attr)
            gm.insert(0, "model", name)
            group_frames.append(gm)
            test = permutation_gap_test(y, oof[name], groups, thresholds[name], n_perm=args.n_perm, seed=args.seed)
            test.insert(0, "attribute", attr)
            test.insert(0, "model", name)
            gap_rows.append(test)
    return pd.concat(group_frames, ignore_index=True), pd.concat(gap_rows, ignore_index=True)


def counterfactual_table(data, thresholds, args):
    rows = []
    for name in ("aware", "naive_bayes"):
        net = make_net(name, args.include_g1).fit(data, alpha=args.alpha)
        for attr in PROTECTED:
            shifts = counterfactual_shift(net, data, attr)
            rows.append(
                {
                    "model": name,
                    "attribute": attr,
                    "mean_shift": shifts["max_abs_shift"].mean(),
                    "max_shift": shifts["max_abs_shift"].max(),
                    "decision_flip_rate": decision_flip_rate(shifts, thresholds[name]),
                }
            )
    return pd.DataFrame(rows)


def sampling_experiment(net, data, args, sizes=(2, 4, 6, 8), reps=2):
    """Compare rejection sampling and likelihood weighting with exact inference
    for random evidence sets taken from real students."""
    rng = np.random.default_rng(args.seed)
    budgets = [b for b in (100, 1_000, 10_000, 100_000) if b <= args.max_samples]
    nodes = [n for n in net.order if n != "risk"]
    rows = []
    for i in rng.choice(len(data), min(args.sampling_students, len(data)), replace=False):
        row = data.iloc[i]
        for k in (s for s in sizes if s <= len(nodes)):
            ev = {str(c): row[str(c)] for c in rng.choice(nodes, k, replace=False)}
            truth = exact_query(net, "risk", ev)["at_risk"]
            for n in budgets:
                for _ in range(reps):
                    for method, fn in (("rejection", rejection_sampling), ("likelihood_weighting", likelihood_weighting)):
                        res = fn(net, "risk", ev, n, rng)
                        est = res.distribution["at_risk"]
                        rows.append(
                            {
                                "method": method,
                                "evidence_size": k,
                                "n_samples": n,
                                "abs_error": abs(est - truth) if not np.isnan(est) else np.nan,
                                "efficiency": res.efficiency,
                                "failed": bool(np.isnan(est)),
                            }
                        )
    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["method", "evidence_size", "n_samples"])
        .agg(mean_abs_error=("abs_error", "mean"), mean_efficiency=("efficiency", "mean"), failure_rate=("failed", "mean"))
        .reset_index()
    )
    # When most runs found no sample that matched the evidence, the average error of
    # the lucky survivors is meaningless (it can even fall as the budget shrinks).
    summary.loc[summary["failure_rate"] > MAX_FAILURE_RATE, "mean_abs_error"] = np.nan
    return summary


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "-" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def gap_wide(gaps: pd.DataFrame) -> pd.DataFrame:
    sub = gaps[gaps["metric"].isin(GAP_METRICS)].copy()
    sub["cell"] = [
        f"{v:.3f} (chance {n:.3f}, p={p:.3f})" for v, n, p in zip(sub["value"], sub["null_mean"], sub["p_value"])
    ]
    wide = sub.pivot(index=["model", "attribute"], columns="metric", values="cell")[GAP_METRICS].reset_index()
    wide.columns.name = None
    return wide


def write_summary(path, args, data, y, perf, gaps, groups, cf, blankets, sampling):
    banner = ""
    if args.synthetic:
        banner = "> **SYNTHETIC DATA. These numbers come from fake students and mean nothing. Do not report them.**\n\n"
    text = f"""# Audit summary

{banner}- Students: {len(data)}; at risk (final grade < 10): {y.mean():.1%}
- Features: {"including" if args.include_g1 else "excluding"} the first-period grade (G1)
- Cross-validation: {args.folds}-fold, seed {args.seed}; prior weight alpha = {args.alpha}
- Operating point: threshold chosen per model so out-of-fold recall is about {args.target_recall:.0%}

## Predictive performance (out-of-fold)

Recall is fixed by the operating point, so compare `precision` and `flag_rate`
(how many students must be flagged to catch that share of at-risk students).
`uses_protected` says whether sex, address or parental education are inputs.

{md_table(perf)}

## Fairness gaps (largest difference between any two groups)

Each cell: observed gap (`chance` = the gap typical of randomly shuffled groups of
these sizes; `p` = share of {args.n_perm} shuffles with a gap at least this large).
A gap is only worth discussing if it clearly exceeds its chance level. The p-values
are uncorrected: with {len(gaps)} tests a few will fall below 0.05 by luck, so look
for patterns across models rather than single cells. Flag-rate and calibration
gaps shuffle groups across all students; TPR/FPR gaps shuffle within at-risk and
not-at-risk students, so differences in base rates do not count against a model there.

{md_table(gap_wide(gaps))}

## Per-group metrics

{md_table(groups[["model", "attribute", "group", "n", "base_rate", "flag_rate", "tpr", "fpr", "calibration_error"]])}

## Counterfactual test: change one protected attribute, keep everything else

{md_table(cf)}

## Markov blanket of `risk`

{chr(10).join(f"- **{m}**: {', '.join(b)}" for m, b in blankets.items())}

## Sampling versus exact inference

`mean_abs_error` is shown as – when more than {MAX_FAILURE_RATE:.0%} of runs found no
sample matching the evidence (`failure_rate`).

{md_table(sampling)}
"""
    Path(path).write_text(text, encoding="utf-8")


def main():
    args = parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        print("*** SYNTHETIC DATA: smoke test only, the numbers mean nothing ***")
    data = make_dataset(args.csv, args.synthetic, args.include_g1, args.cache_dir, args.seed)
    y = labels(data)
    print(f"{len(data)} students, {y.mean():.1%} at risk (final grade < 10)")

    oof = cross_validated_predictions(data, y, args)
    thresholds = {m: choose_threshold(y, p, args.target_recall) for m, p in oof.items()}
    perf = performance_table(y, oof, thresholds)
    print(perf.round(3).to_string(index=False))

    groups, gaps = fairness_audit(data, y, oof, thresholds, args)
    cf = counterfactual_table(data, thresholds, args)
    blankets = {m: make_net(m, args.include_g1).markov_blanket("risk") for m in VARIANTS}
    sampling = sampling_experiment(make_net("aware", args.include_g1).fit(data, alpha=args.alpha), data, args)

    perf.to_csv(out / "performance.csv", index=False)
    groups.to_csv(out / "group_metrics.csv", index=False)
    gaps.to_csv(out / "fairness_gaps.csv", index=False)
    cf.to_csv(out / "counterfactual.csv", index=False)
    sampling.to_csv(out / "sampling.csv", index=False)
    (out / "markov_blankets.json").write_text(json.dumps(blankets, indent=2))
    write_summary(out / "summary.md", args, data, y, perf, gaps, groups, cf, blankets, sampling)

    plot_roc(y, {m: oof[m] for m in MODELS}, out / "figures" / "roc.png")
    for model in ("unaware", "aware"):
        plot_group_rates(groups[groups["model"] == model], model, out / "figures" / f"group_rates_{model}.png")
    plot_sampling(sampling, out / "figures" / "sampling.png")
    print(f"wrote {out}/summary.md and figures")


if __name__ == "__main__":
    main()
