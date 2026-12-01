"""The network structures compared in this project.

``aware``       risk depends on the protected attributes directly
``unaware``     protected attributes removed ("fairness through unawareness")
``naive_bayes`` risk is the single parent of every feature

The shared structure is a *modelling assumption from domain reasoning*: it is
neither learned from the data nor a causal claim. Edges say "this is a plausible
direct dependency", nothing more.
"""
from __future__ import annotations

from .bayesnet import BayesNet
from .data import PROTECTED, STATES

VARIANTS = ("unaware", "aware", "naive_bayes")


def student_parents(variant: str = "unaware", include_g1: bool = False) -> dict[str, list[str]]:
    if variant == "naive_bayes":
        features = [n for n in STATES if n != "risk" and (include_g1 or n != "g1")]
        return {"risk": [], **{f: ["risk"] for f in features}}
    if variant not in ("aware", "unaware"):
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")

    parents = {
        "sex": [],
        "address": [],
        "parent_edu": ["address"],
        "studytime": ["sex", "parent_edu"],
        "failures": ["parent_edu"],
        "higher_ed": ["parent_edu"],
        "alcohol": ["sex"],
        "goout": ["sex"],
        "absences": ["alcohol", "goout"],
    }
    risk = ["failures", "studytime", "absences", "higher_ed"]
    if include_g1:
        parents["g1"] = ["studytime", "failures"]
        risk.append("g1")
    if variant == "aware":
        risk += list(PROTECTED)
    parents["risk"] = risk

    if variant == "unaware":
        drop = set(PROTECTED)
        parents = {n: [p for p in ps if p not in drop] for n, ps in parents.items() if n not in drop}
    return parents


def make_net(variant: str = "unaware", include_g1: bool = False) -> BayesNet:
    """An unfitted network; call ``.fit(df)`` on the discretised data.

    The risk table has many parent combinations and few students per combination,
    so it is smoothed hierarchically: a rare combination falls back to the table
    over its most informative parents (the order below), and the protected
    attributes of the ``aware`` variant come last, so they only move a
    prediction where the data supports it.
    """
    parents = student_parents(variant, include_g1)
    backoff = None
    if variant in ("aware", "unaware"):
        order = (["g1"] if include_g1 else []) + ["failures", "studytime", "absences", "higher_ed"]
        backoff = {"risk": order + [p for p in parents["risk"] if p not in order]}
    return BayesNet({n: STATES[n] for n in parents}, parents, backoff)
