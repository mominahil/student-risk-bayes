"""Bayesian early-warning system for at-risk students, with a fairness audit."""

from .bayesnet import BayesNet
from .data import PROTECTED, STATES
from .inference import (
    ZeroProbabilityEvidence,
    exact_query,
    likelihood_weighting,
    predict_proba,
    prior_sample,
    rejection_sampling,
)
from .structures import make_net

__version__ = "0.1.0"

__all__ = [
    "BayesNet",
    "PROTECTED",
    "STATES",
    "ZeroProbabilityEvidence",
    "exact_query",
    "likelihood_weighting",
    "make_net",
    "predict_proba",
    "prior_sample",
    "rejection_sampling",
]
