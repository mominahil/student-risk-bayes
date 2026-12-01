import numpy as np
import pandas as pd
import pytest

from student_risk.bayesnet import BayesNet
from student_risk.data import discretise
from student_risk.fairness import (
    choose_threshold,
    counterfactual_shift,
    decision_flip_rate,
    fairness_gaps,
    group_metrics,
    permutation_gap_test,
)
from student_risk.structures import make_net
from student_risk.synthetic import make_raw_students

GROUPS = np.array(["a", "a", "b", "b"] * 25)
Y = np.array([0, 1, 0, 1] * 25)


def test_identical_groups_have_zero_gaps():
    p = np.array([0.2, 0.8, 0.2, 0.8] * 25)
    gaps = fairness_gaps(Y, p, GROUPS, threshold=0.5)
    assert gaps["flag_rate_gap"] == 0 and gaps["equalized_odds_gap"] == 0
    assert gaps["flag_rate_ratio"] == 1


def test_biased_scores_produce_expected_gaps():
    p = np.array([0.2, 0.8, 0.6, 0.9] * 25)  # group b is flagged more, including non-risk students
    gaps = fairness_gaps(Y, p, GROUPS, threshold=0.5)
    assert gaps["flag_rate_gap"] == pytest.approx(0.5)
    assert gaps["fpr_gap"] == pytest.approx(1.0)
    assert gaps["tpr_gap"] == pytest.approx(0.0)
    assert gaps["equalized_odds_gap"] == pytest.approx(1.0)


def test_group_metrics_columns_and_counts():
    p = np.array([0.2, 0.8, 0.6, 0.9] * 25)
    m = group_metrics(Y, p, GROUPS, 0.5)
    assert list(m["group"]) == ["a", "b"] and list(m["n"]) == [50, 50]
    assert m.loc[0, "auc"] == 1.0


def test_vectorised_gaps_match_group_metrics():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    groups = rng.choice(["a", "b", "c"], 300)
    p = np.clip(0.3 * y + rng.normal(0.3, 0.2, 300), 0, 1)
    m = group_metrics(y, p, groups, 0.45, with_auc=False)
    gaps = fairness_gaps(y, p, groups, 0.45)
    for gap, column in (("flag_rate_gap", "flag_rate"), ("tpr_gap", "tpr"), ("fpr_gap", "fpr"),
                        ("calibration_gap", "calibration_error")):
        assert gaps[gap] == pytest.approx(m[column].max() - m[column].min()), gap


def test_permutation_test_separates_real_bias_from_noise():
    rng = np.random.default_rng(0)
    n = 600
    y = rng.integers(0, 2, n)
    groups = rng.choice(["a", "b"], n)
    fair = np.clip(0.4 * y + rng.normal(0.3, 0.15, n), 0, 1)  # same scores for both groups
    biased = np.clip(fair + 0.25 * (groups == "b"), 0, 1)  # group b is scored higher
    p_fair = permutation_gap_test(y, fair, groups, 0.5, n_perm=300, seed=1).set_index("metric")
    p_bias = permutation_gap_test(y, biased, groups, 0.5, n_perm=300, seed=1).set_index("metric")
    assert p_fair.loc["flag_rate_gap", "p_value"] > 0.05
    assert p_fair.loc["fpr_gap", "p_value"] > 0.05
    assert p_bias.loc["flag_rate_gap", "p_value"] < 0.01
    assert p_bias.loc["fpr_gap", "p_value"] < 0.01
    assert (p_fair["null_mean"] > 0).all()  # a "gap" is positive even by chance


def test_base_rate_differences_alone_do_not_fail_the_error_rate_test():
    # Scores are a perfect function of y, so error rates are identical in both groups,
    # even though group b has a much higher base rate and is therefore flagged far more.
    rng = np.random.default_rng(0)
    groups = np.array(["a"] * 400 + ["b"] * 400)
    y = np.concatenate([rng.random(400) < 0.1, rng.random(400) < 0.4]).astype(int)
    p = np.where(y == 1, 0.9, 0.1)
    out = permutation_gap_test(y, p, groups, 0.5, n_perm=300, seed=2).set_index("metric")
    assert out.loc["flag_rate_gap", "p_value"] < 0.01
    assert out.loc["tpr_gap", "value"] == 0 and out.loc["fpr_gap", "value"] == 0
    assert out.loc["equalized_odds_gap", "p_value"] == pytest.approx(1.0)


def test_chance_gap_is_larger_when_a_group_has_few_students():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.15).astype(int)
    p = rng.random(n)
    balanced = rng.choice(["a", "b"], n)
    lopsided = np.where(np.arange(n) < 40, "b", "a")  # group b has only 40 students
    big = permutation_gap_test(y, p, balanced, 0.5, n_perm=200, seed=0).set_index("metric")
    small = permutation_gap_test(y, p, lopsided, 0.5, n_perm=200, seed=0).set_index("metric")
    assert small.loc["tpr_gap", "null_mean"] > big.loc["tpr_gap", "null_mean"]


def test_choose_threshold_meets_target_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.2, 500), 0, 1)
    t = choose_threshold(y, p, target_recall=0.8)
    assert (p[y == 1] >= t).mean() >= 0.8


def test_flipping_an_attribute_screened_off_by_observed_features_changes_nothing():
    # sex -> x -> risk: once x is observed, sex carries no extra information.
    states = {"sex": ["f", "m"], "x": ["lo", "hi"], "risk": ["ok", "at_risk"]}
    net = BayesNet(states, {"sex": [], "x": ["sex"], "risk": ["x"]})
    net.cpts = {
        "sex": np.array([0.5, 0.5]),
        "x": np.array([[0.7, 0.3], [0.4, 0.6]]),
        "risk": np.array([[0.9, 0.1], [0.5, 0.5]]),
    }
    df = pd.DataFrame({"sex": ["f", "m", "f"], "x": ["lo", "hi", "hi"]})
    shifts = counterfactual_shift(net, df, "sex")
    assert np.allclose(shifts["max_abs_shift"], 0.0)


def test_direct_dependence_is_detected():
    data = discretise(make_raw_students(n=3000, seed=2, rural_penalty=3.0))
    aware = make_net("aware").fit(data)
    shifts = counterfactual_shift(aware, data.head(300), "address")
    assert shifts["max_abs_shift"].mean() > 0.05
    assert 0 < decision_flip_rate(shifts, 0.2) <= 1


def test_attribute_must_be_in_network(data):
    with pytest.raises(ValueError):
        counterfactual_shift(make_net("unaware").fit(data), data.head(5), "sex")
