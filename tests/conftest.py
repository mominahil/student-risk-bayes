import numpy as np
import pytest

from student_risk.bayesnet import BayesNet
from student_risk.data import discretise
from student_risk.structures import make_net
from student_risk.synthetic import make_raw_students


@pytest.fixture(scope="session")
def data():
    return discretise(make_raw_students(n=649, seed=1), include_g1=False)


@pytest.fixture(scope="session")
def aware_net(data):
    return make_net("aware").fit(data)


@pytest.fixture()
def sprinkler():
    """Cloudy -> (Sprinkler, Rain) -> WetGrass, the textbook example."""
    states = {n: ["F", "T"] for n in "CSRW"}
    net = BayesNet(states, {"C": [], "S": ["C"], "R": ["C"], "W": ["S", "R"]})
    net.cpts = {
        "C": np.array([0.5, 0.5]),
        "S": np.array([[0.5, 0.5], [0.9, 0.1]]),
        "R": np.array([[0.8, 0.2], [0.2, 0.8]]),
        "W": np.array([[[1.0, 0.0], [0.1, 0.9]], [[0.1, 0.9], [0.01, 0.99]]]),
    }
    return net
