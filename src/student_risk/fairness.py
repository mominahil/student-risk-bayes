"""Fairness audit: group metrics, gaps with permutation tests, and a
counterfactual "flip the attribute" test.

A student is *flagged* when P(at_risk) >= threshold. Flagging can mean support
or stigma, so the audit looks at both sides: missed students (true-positive
rate) and unnecessary flags (false-positive rate).

Why permutation tests and not bootstrap intervals: a "gap" is the largest
minus the smallest group value, so it is never negative and its estimate is
biased upward when groups are small. A percentile bootstrap of such a statistic
can even exclude the observed gap. Instead we ask: how big would the gap be if
group membership had nothing to do with how the model treats students?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

from .bayesnet import BayesNet
from .inference import predict_proba

# Gaps that have a permutation test (flag_rate_ratio is a summary, not a test target).
TESTED_GAPS = ("flag_rate_gap", "tpr_gap", "fpr_gap", "equalized_odds_gap", "calibration_gap")
_GLOBAL_NULL = ("flag_rate_gap", "calibration_gap")  # shuffle groups across all students
_STRATIFIED_NULL = ("tpr_gap", "fpr_gap", "equalized_odds_gap")  # shuffle within at-risk / not at-risk


def choose_threshold(y, p, target_recall: float = 0.75) -> float:
    """Highest threshold whose recall is still at least ``target_recall``."""
    _, recall, thresholds = precision_recall_curve(y, p)
    ok = recall[:-1] >= target_recall
    return float(thresholds[ok].max() if ok.any() else thresholds.min())


def group_metrics(y, p, groups, threshold: float, with_auc: bool = True) -> pd.DataFrame:
    """One row per group: size, base rate, flag rate, TPR, FPR, precision,
    calibration error (mean prediction minus observed rate) and AUC."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    groups = np.asarray(groups)
    flag = p >= threshold
    rows = []
    for g in np.unique(groups):
        m = groups == g
        yg, pg, fg = y[m], p[m], flag[m]
        pos, neg = yg == 1, yg == 0
        rows.append(
            {
                "group": g,
                "n": int(m.sum()),
                "base_rate": yg.mean(),
                "flag_rate": fg.mean(),
                "tpr": fg[pos].mean() if pos.any() else np.nan,
                "fpr": fg[neg].mean() if neg.any() else np.nan,
                "precision": yg[fg].mean() if fg.any() else np.nan,
                "mean_pred": pg.mean(),
                "calibration_error": pg.mean() - yg.mean(),
                "auc": roc_auc_score(yg, pg) if with_auc and pos.any() and neg.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _spread(values) -> float:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.max() - v.min()) if len(v) >= 2 else float("nan")


def _rates(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _gap_values(y: np.ndarray, p: np.ndarray, flag: np.ndarray, codes: np.ndarray, k: int) -> dict[str, float]:
    """All gaps for integer group ``codes`` (vectorised, used inside permutation loops)."""
    pos = y == 1
    n = np.bincount(codes, minlength=k).astype(float)
    n_pos = np.bincount(codes[pos], minlength=k).astype(float)
    flagged = np.bincount(codes[flag], minlength=k).astype(float)
    tp = np.bincount(codes[pos & flag], minlength=k).astype(float)
    fp = np.bincount(codes[~pos & flag], minlength=k).astype(float)
    flag_rate = _rates(flagged, n)
    tpr = _rates(tp, n_pos)
    fpr = _rates(fp, n - n_pos)
    calibration = _rates(np.bincount(codes, weights=p, minlength=k) - np.bincount(codes, weights=y, minlength=k), n)

    tpr_gap, fpr_gap = _spread(tpr), _spread(fpr)
    both = [g for g in (tpr_gap, fpr_gap) if not np.isnan(g)]
    top = np.nanmax(flag_rate) if len(flag_rate) else np.nan
    return {
        "flag_rate_gap": _spread(flag_rate),
        "flag_rate_ratio": float(np.nanmin(flag_rate) / top) if top > 0 else float("nan"),
        "tpr_gap": tpr_gap,
        "fpr_gap": fpr_gap,
        "equalized_odds_gap": max(both) if both else float("nan"),
        "calibration_gap": _spread(calibration),
    }


def _prepare(y, p, groups, threshold):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    values, codes = np.unique(np.asarray(groups), return_inverse=True)
    return y, p, p >= threshold, codes, len(values)


def fairness_gaps(y, p, groups, threshold: float) -> dict[str, float]:
    """Largest difference between any two groups for each metric."""
    y, p, flag, codes, k = _prepare(y, p, groups, threshold)
    return _gap_values(y, p, flag, codes, k)


def permutation_gap_test(y, p, groups, threshold: float, n_perm: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Compare every observed gap with the gaps seen under shuffled group labels.

    Returns one row per gap with ``value`` (observed), ``null_mean`` (the gap you
    would typically see from chance alone, given these group sizes) and
    ``p_value`` (share of shuffles whose gap is at least as large).

    Flag-rate and calibration gaps shuffle group labels across all students
    ("is flagging unrelated to group?"). TPR and FPR gaps shuffle within the
    at-risk and not-at-risk students separately ("among equally at-risk students,
    is flagging unrelated to group?"), so real differences in base rates between
    groups do not count as evidence against the model.
    """
    y, p, flag, codes, k = _prepare(y, p, groups, threshold)
    observed = _gap_values(y, p, flag, codes, k)
    rng = np.random.default_rng(seed)
    pos_idx, neg_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)

    null = {m: np.zeros(n_perm) for m in TESTED_GAPS}
    for b in range(n_perm):
        shuffled = rng.permutation(codes)
        within = codes.copy()
        within[pos_idx] = rng.permutation(codes[pos_idx])
        within[neg_idx] = rng.permutation(codes[neg_idx])
        a = _gap_values(y, p, flag, shuffled, k)
        w = _gap_values(y, p, flag, within, k)
        for m in _GLOBAL_NULL:
            null[m][b] = np.nan_to_num(a[m], nan=0.0)
        for m in _STRATIFIED_NULL:
            null[m][b] = np.nan_to_num(w[m], nan=0.0)

    rows = []
    for m in TESTED_GAPS:
        obs = observed[m]
        p_val = float("nan") if np.isnan(obs) else (1 + int((null[m] >= obs - 1e-12).sum())) / (1 + n_perm)
        rows.append({"metric": m, "value": obs, "null_mean": float(null[m].mean()), "p_value": p_val})
    return pd.DataFrame(rows)


def counterfactual_shift(
    net: BayesNet, df: pd.DataFrame, attribute: str, query: str = "risk", positive: str = "at_risk"
) -> pd.DataFrame:
    """P(positive) for every student under each value of ``attribute`` with all
    other evidence unchanged, plus ``max_abs_shift`` (largest minus smallest).

    Only the *direct* dependence of the prediction on the attribute shows up
    here. Effects that travel through other features (e.g. study time) do not,
    because those features are held fixed.
    """
    if attribute not in net.states:
        raise ValueError(f"{attribute!r} is not in this network")
    out = {}
    for value in net.states[attribute]:
        alt = df.copy()
        alt[attribute] = value
        out[value] = predict_proba(net, alt, query, positive)
    probs = pd.DataFrame(out, index=df.index)
    probs["max_abs_shift"] = probs.max(axis=1) - probs.min(axis=1)
    return probs


def decision_flip_rate(shifts: pd.DataFrame, threshold: float) -> float:
    """Share of students whose flagged/not-flagged decision changes under some
    value of the attribute."""
    probs = shifts.drop(columns="max_abs_shift")
    flags = probs >= threshold
    return float((flags.nunique(axis=1) > 1).mean())
