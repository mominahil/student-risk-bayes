import itertools

import numpy as np
import pytest

from student_risk.inference import (
    ZeroProbabilityEvidence,
    exact_query,
    likelihood_weighting,
    predict_proba,
    prior_sample,
    rejection_sampling,
)
from student_risk.bayesnet import BayesNet


def brute_force(net, query, evidence):
    """Sum the full joint distribution; slow but obviously correct."""
    totals = dict.fromkeys(net.states[query], 0.0)
    for combo in itertools.product(*(net.states[n] for n in net.order)):
        assign = dict(zip(net.order, combo))
        if any(assign[k] != v for k, v in evidence.items()):
            continue
        p = 1.0
        for node in net.order:
            idx = tuple(net.states[q].index(assign[q]) for q in net.parents[node] + [node])
            p *= net.cpts[node][idx]
        totals[assign[query]] += p
    z = sum(totals.values())
    return {k: v / z for k, v in totals.items()}


def test_textbook_sprinkler_values(sprinkler):
    assert exact_query(sprinkler, "R", {"W": "T"})["T"] == pytest.approx(0.7079, abs=1e-3)
    assert exact_query(sprinkler, "S", {"W": "T"})["T"] == pytest.approx(0.4298, abs=1e-3)


def test_variable_elimination_matches_brute_force_on_student_net(aware_net, data):
    rng = np.random.default_rng(0)
    others = [n for n in aware_net.order if n != "risk"]
    for i in rng.choice(len(data), 8, replace=False):
        row = data.iloc[i]
        chosen = rng.choice(others, rng.integers(0, len(others) + 1), replace=False)
        ev = {str(c): row[str(c)] for c in chosen}
        got = exact_query(aware_net, "risk", ev)
        want = brute_force(aware_net, "risk", ev)
        assert got["at_risk"] == pytest.approx(want["at_risk"], abs=1e-9)


def test_markov_blanket_screens_off_everything_else(aware_net, data):
    row = data.iloc[3]
    for node in aware_net.order:
        everything = {n: row[n] for n in aware_net.order if n != node}
        blanket = {n: row[n] for n in aware_net.markov_blanket(node)}
        full = exact_query(aware_net, node, everything)
        small = exact_query(aware_net, node, blanket)
        for state in full:
            assert full[state] == pytest.approx(small[state], abs=1e-9), node


def test_likelihood_weighting_converges(sprinkler):
    res = likelihood_weighting(sprinkler, "R", {"W": "T"}, 200_000, rng=0)
    assert res.distribution["T"] == pytest.approx(0.7079, abs=0.01)
    assert 0 < res.efficiency <= 1


def test_rejection_sampling_converges(sprinkler):
    res = rejection_sampling(sprinkler, "R", {"W": "T"}, 200_000, rng=0)
    assert res.distribution["T"] == pytest.approx(0.7079, abs=0.01)
    assert res.efficiency == pytest.approx(0.647, abs=0.01)  # P(W = T)


def test_prior_sampling_matches_marginals(sprinkler):
    s = prior_sample(sprinkler, 200_000, rng=0)
    assert s["C"].mean() == pytest.approx(0.5, abs=0.01)
    assert exact_query(sprinkler, "W")["T"] == pytest.approx(0.6471, abs=1e-3)
    assert s["W"].mean() == pytest.approx(0.6471, abs=0.01)


def test_rejection_fails_when_evidence_is_rare_but_weighting_does_not(aware_net, data):
    row = data.iloc[0]
    ev = {n: row[n] for n in aware_net.order if n != "risk"}  # all 9 other variables
    rej = rejection_sampling(aware_net, "risk", ev, 2_000, rng=0)
    lw = likelihood_weighting(aware_net, "risk", ev, 2_000, rng=0)
    assert rej.efficiency < 0.05
    assert not np.isnan(lw.distribution["at_risk"])


def test_zero_probability_evidence(sprinkler):
    sprinkler.cpts["W"] = np.array([[[1.0, 0.0]] * 2] * 2)  # grass is never wet
    with pytest.raises(ZeroProbabilityEvidence):
        exact_query(sprinkler, "R", {"W": "T"})


def test_invalid_inputs(sprinkler):
    with pytest.raises(ValueError):
        exact_query(sprinkler, "R", {"W": "maybe"})
    with pytest.raises(ValueError):
        exact_query(sprinkler, "R", {"ghost": "T"})
    with pytest.raises(ValueError):
        exact_query(sprinkler, "R", {"R": "T"})


def test_predict_proba_ignores_unknown_columns_and_missing_values(data):
    from student_risk.structures import make_net

    net = make_net("unaware").fit(data)
    p = predict_proba(net, data.head(20))  # sex/address/parent_edu columns are ignored
    assert p.shape == (20,) and ((p > 0) & (p < 1)).all()
    blank = data.head(1).copy()
    for col in net.order:
        if col != "risk":
            blank[col] = np.nan
    assert predict_proba(net, blank)[0] == pytest.approx(exact_query(net, "risk")["at_risk"])
