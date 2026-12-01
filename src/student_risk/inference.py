"""Exact inference (variable elimination) and the three sampling methods from the
course: prior sampling, rejection sampling and likelihood weighting.

Evidence is always a dict ``{variable: state_label}``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .bayesnet import BayesNet


class ZeroProbabilityEvidence(ValueError):
    """The evidence has probability zero under the network."""


# ------------------------------------------------------------------ factors
class Factor:
    """A table over a tuple of variables (a numpy array with one axis each)."""

    def __init__(self, scope, table):
        self.scope = tuple(scope)
        self.table = np.asarray(table, dtype=float)
        if self.table.ndim != len(self.scope):
            raise ValueError("table dimensions do not match scope")


def _letters(scope, names) -> str:
    return "".join(names[v] for v in scope)


def multiply(f: Factor, g: Factor) -> Factor:
    scope = tuple(dict.fromkeys(f.scope + g.scope))
    names = {v: chr(97 + i) for i, v in enumerate(scope)}
    expr = f"{_letters(f.scope, names)},{_letters(g.scope, names)}->{_letters(scope, names)}"
    return Factor(scope, np.einsum(expr, f.table, g.table))


def sum_out(f: Factor, var: str) -> Factor:
    axis = f.scope.index(var)
    return Factor(f.scope[:axis] + f.scope[axis + 1:], f.table.sum(axis=axis))


def reduce_factor(f: Factor, evidence: dict[str, int]) -> Factor:
    """Fix the evidence variables to their observed state."""
    if not any(v in evidence for v in f.scope):
        return f
    index = tuple(evidence.get(v, slice(None)) for v in f.scope)
    return Factor(tuple(v for v in f.scope if v not in evidence), f.table[index])


def _encode_evidence(net: BayesNet, query: str, evidence: dict[str, str]) -> dict[str, int]:
    if query not in net.states:
        raise ValueError(f"unknown query variable {query!r}")
    if query in evidence:
        raise ValueError("the query variable cannot also be evidence")
    encoded = {}
    for var, state in evidence.items():
        if var not in net.states:
            raise ValueError(f"unknown evidence variable {var!r}")
        if state not in net.states[var]:
            raise ValueError(f"{state!r} is not a state of {var!r}; expected one of {net.states[var]}")
        encoded[var] = net.states[var].index(state)
    return encoded


# ----------------------------------------------------------- exact inference
def exact_query(net: BayesNet, query: str, evidence: dict[str, str] | None = None) -> dict[str, float]:
    """P(query | evidence) by variable elimination.

    Barren nodes (not ancestors of the query or the evidence) are dropped first,
    evidence is applied to every factor, and hidden variables are eliminated
    greedily, smallest resulting factor first.
    """
    net.require_fitted()
    evidence = dict(evidence or {})
    ev = _encode_evidence(net, query, evidence)

    keep = net.relevant_nodes({query, *evidence})
    factors = [reduce_factor(Factor(net.parents[n] + [n], net.cpts[n]), ev) for n in keep]
    hidden = [n for n in keep if n != query and n not in ev]

    while hidden:
        def cost(var: str) -> int:
            scope = set().union(*(f.scope for f in factors if var in f.scope)) - {var}
            return int(np.prod([net.card(u) for u in scope])) if scope else 1

        var = min(hidden, key=cost)
        hidden.remove(var)
        involved = [f for f in factors if var in f.scope]
        factors = [f for f in factors if var not in f.scope]
        if involved:
            product = involved[0]
            for f in involved[1:]:
                product = multiply(product, f)
            factors.append(sum_out(product, var))

    joint = factors[0]
    for f in factors[1:]:
        joint = multiply(joint, f)
    assert joint.scope == (query,), joint.scope

    total = joint.table.sum()
    if not total > 0:
        raise ZeroProbabilityEvidence(f"evidence {evidence} has probability zero")
    return dict(zip(net.states[query], (joint.table / total).tolist()))


def predict_proba(
    net: BayesNet, df: pd.DataFrame, query: str = "risk", positive: str = "at_risk"
) -> np.ndarray:
    """P(query = positive | every other network variable present in ``df``).

    Columns the network does not contain (e.g. protected attributes for the
    unaware model) are ignored; missing values (NaN) count as unobserved.
    """
    cols = [n for n in net.order if n != query and n in df.columns]
    out = np.empty(len(df))
    cache: dict[tuple, float] = {}
    for i, row in enumerate(zip(*(df[c].tolist() for c in cols))):
        if row not in cache:
            ev = {c: v for c, v in zip(cols, row) if not pd.isna(v)}
            cache[row] = exact_query(net, query, ev)[positive]
        out[i] = cache[row]
    return out


# ------------------------------------------------------------------ sampling
def _sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inverse-CDF sampling, one draw per row of ``probs``."""
    u = rng.random(probs.shape[0])
    cumulative = probs.cumsum(axis=1)
    return np.minimum((u[:, None] >= cumulative).sum(axis=1), probs.shape[1] - 1)


def _cpt_rows(net: BayesNet, node: str, samples: dict[str, np.ndarray], n: int) -> np.ndarray:
    """For each of the n samples, the row of the node's CPT picked by its parents."""
    cpt = net.cpts[node]
    parents = net.parents[node]
    if not parents:
        return np.broadcast_to(cpt, (n, cpt.shape[-1]))
    return cpt[tuple(samples[p] for p in parents)]


def prior_sample(net: BayesNet, n: int, rng=None, nodes=None) -> dict[str, np.ndarray]:
    """Draw ``n`` joint samples in topological order (integer state codes).
    ``nodes`` restricts sampling to an ancestrally closed subset."""
    net.require_fitted()
    rng = np.random.default_rng(rng)
    keep = set(nodes) if nodes is not None else set(net.order)
    samples: dict[str, np.ndarray] = {}
    for node in net.order:
        if node in keep:
            samples[node] = _sample_categorical(_cpt_rows(net, node, samples, n), rng)
    return samples


@dataclass
class SamplingResult:
    distribution: dict[str, float]
    n_samples: int
    n_effective: float  # accepted samples (rejection) or effective sample size (weighting)

    @property
    def efficiency(self) -> float:
        return self.n_effective / self.n_samples


def rejection_sampling(net: BayesNet, query: str, evidence: dict[str, str], n: int, rng=None) -> SamplingResult:
    """Sample from the prior and keep only the samples that match the evidence.
    The distribution is NaN if no sample survives."""
    rng = np.random.default_rng(rng)
    ev = _encode_evidence(net, query, evidence)
    samples = prior_sample(net, n, rng, nodes=net.relevant_nodes({query, *evidence}))
    keep = np.ones(n, dtype=bool)
    for var, state in ev.items():
        keep &= samples[var] == state
    accepted = int(keep.sum())
    k = net.card(query)
    if accepted == 0:
        dist = np.full(k, np.nan)
    else:
        dist = np.bincount(samples[query][keep], minlength=k) / accepted
    return SamplingResult(dict(zip(net.states[query], dist.tolist())), n, float(accepted))


def likelihood_weighting(net: BayesNet, query: str, evidence: dict[str, str], n: int, rng=None) -> SamplingResult:
    """Fix the evidence, sample everything else, and weight each sample by the
    probability of the evidence given its sampled parents."""
    net.require_fitted()
    rng = np.random.default_rng(rng)
    ev = _encode_evidence(net, query, evidence)
    samples: dict[str, np.ndarray] = {}
    weights = np.ones(n)
    for node in net.relevant_nodes({query, *evidence}):
        rows = _cpt_rows(net, node, samples, n)
        if node in ev:
            samples[node] = np.full(n, ev[node])
            weights *= rows[:, ev[node]]
        else:
            samples[node] = _sample_categorical(rows, rng)
    k = net.card(query)
    total = weights.sum()
    if total == 0:
        return SamplingResult(dict(zip(net.states[query], [float("nan")] * k)), n, 0.0)
    dist = np.bincount(samples[query], weights=weights, minlength=k) / total
    ess = total**2 / np.sum(weights**2)
    return SamplingResult(dict(zip(net.states[query], dist.tolist())), n, float(ess))
