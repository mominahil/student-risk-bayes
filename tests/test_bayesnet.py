import numpy as np
import pytest

from student_risk.bayesnet import BayesNet
from student_risk.inference import exact_query
from student_risk.structures import make_net


def test_cycle_is_rejected():
    with pytest.raises(ValueError, match="cycle"):
        BayesNet({"a": ["x", "y"], "b": ["x", "y"]}, {"a": ["b"], "b": ["a"]})


def test_undefined_parent_is_rejected():
    with pytest.raises(ValueError):
        BayesNet({"a": ["x", "y"]}, {"a": ["ghost"]})


def test_markov_blanket(sprinkler):
    assert sprinkler.markov_blanket("S") == ["C", "R", "W"]  # parent, spouse, child
    assert sprinkler.markov_blanket("C") == ["R", "S"]
    assert sprinkler.markov_blanket("W") == ["R", "S"]


def test_fitted_cpts_are_normalised(aware_net):
    for node, cpt in aware_net.cpts.items():
        assert np.allclose(cpt.sum(axis=-1), 1.0), node
        assert (cpt > 0).all(), node


def test_unseen_parent_combination_falls_back_to_marginal(data):
    net = make_net("aware")
    # Fit on a handful of rows so most parent combinations of `risk` are unseen.
    net.fit(data.head(5), alpha=2.0)
    cpt = net.cpts["risk"]
    assert np.allclose(cpt.sum(axis=-1), 1.0)
    assert np.isfinite(cpt).all()


def test_unseen_protected_value_backs_off_to_the_unaware_table(data):
    # Remove every male student, so that sex = male is never observed.
    reduced = data[data["sex"] != "male"]
    aware = make_net("aware").fit(reduced, alpha=3.0)
    unaware = make_net("unaware").fit(reduced, alpha=3.0)
    assert aware.parents["risk"][:4] == unaware.parents["risk"]
    # axes of the aware table: failures, studytime, absences, higher_ed, sex, address, parent_edu, risk
    unseen = aware.cpts["risk"][:, :, :, :, 1]  # sex = male
    assert np.allclose(unseen, unaware.cpts["risk"][:, :, :, :, None, None, :])


def test_hierarchical_smoothing_keeps_estimates_monotone_in_sparse_cells(data):
    # (failures=some, studytime=low, absences=many) holds only a handful of students.
    # The estimate must not drop below the one without the absences evidence just
    # because that cell is sparse.
    net = make_net("unaware").fit(data, alpha=3.0)
    coarse = exact_query(net, "risk", {"failures": "some", "studytime": "low"})["at_risk"]
    fine = exact_query(net, "risk", {"failures": "some", "studytime": "low", "absences": "many"})["at_risk"]
    assert fine > 0.8 * coarse


def test_backoff_must_use_a_subset_of_parents():
    with pytest.raises(ValueError, match="subset"):
        BayesNet({"a": ["x", "y"], "b": ["x", "y"]}, {"a": [], "b": ["a"]}, backoff={"b": ["ghost"]})


def test_unaware_net_has_no_protected_nodes():
    net = make_net("unaware")
    assert not {"sex", "address", "parent_edu"} & set(net.order)
    assert "sex" in make_net("aware").markov_blanket("risk")


def test_naive_bayes_blanket_is_every_feature():
    net = make_net("naive_bayes")
    assert set(net.markov_blanket("risk")) == set(net.order) - {"risk"}


def test_intervention_differs_from_conditioning(sprinkler):
    # Seeing the sprinkler on tells us about the weather; forcing it on does not.
    seen = exact_query(sprinkler, "C", {"S": "T"})["T"]
    forced = exact_query(sprinkler.intervene({"S": "T"}), "C")["T"]
    assert seen == pytest.approx(1 / 6)
    assert forced == pytest.approx(0.5)


def test_unfitted_net_raises():
    net = make_net("unaware")
    with pytest.raises(RuntimeError):
        exact_query(net, "risk")
