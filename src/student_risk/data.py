"""Load the UCI Student Performance data and discretise it for a Bayesian network.

Every variable becomes a small set of named states. The state lists live in
``STATES`` (not inferred from the data) so that a cross-validation fold that
happens to miss a category still gets a correctly shaped table.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

UCI_ID = 320
PASS_MARK = 10  # grades run 0-20; G3 below 10 counts as failing the course

# Ordered states per variable. The last state of ``risk`` is the positive class.
STATES: dict[str, list[str]] = {
    "sex": ["female", "male"],
    "address": ["urban", "rural"],
    "parent_edu": ["low", "mid", "high"],
    "studytime": ["low", "mid", "high"],
    "failures": ["none", "some"],
    "absences": ["none", "few", "many"],
    "higher_ed": ["yes", "no"],
    "alcohol": ["low", "high"],
    "goout": ["low", "mid", "high"],
    "g1": ["low", "mid", "high"],
    "risk": ["ok", "at_risk"],
}

# Protected attributes and socio-economic proxies that the fairness audit looks at.
PROTECTED = ("sex", "address", "parent_edu")

REQUIRED_RAW = [
    "sex", "address", "Medu", "Fedu", "studytime", "failures", "absences",
    "higher", "Dalc", "Walc", "goout", "G1", "G3",
]


def load_raw(csv_path: str | Path | None = None, cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Return the raw table (features + G1/G2/G3).

    Order of preference: an explicit CSV (e.g. ``student-por.csv`` from the UCI
    zip), a cached copy, then a download with ``ucimlrepo``.
    """
    if csv_path is not None:
        return pd.read_csv(csv_path, sep=None, engine="python")

    cache = Path(cache_dir) / "student_performance_raw.csv" if cache_dir else None
    if cache is not None and cache.exists():
        return pd.read_csv(cache)

    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "ucimlrepo is not installed. Run `pip install ucimlrepo`, or pass "
            "--csv path/to/student-por.csv, or use --synthetic."
        ) from exc

    dataset = fetch_ucirepo(id=UCI_ID)
    raw = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache, index=False)
    return raw


def discretise(raw: pd.DataFrame, include_g1: bool = False) -> pd.DataFrame:
    """Turn raw columns into the named states used by the network.

    ``risk`` is ``at_risk`` when the final grade G3 is below ``PASS_MARK``.
    ``g1`` (first-period grade) is only included when ``include_g1`` is set:
    without it the model is a *pre-term* warning, with it an *after the first
    assessment* warning.
    """
    missing = [c for c in REQUIRED_RAW if c not in raw.columns]
    if missing:
        raise ValueError(f"raw data is missing columns: {missing}")

    d = pd.DataFrame(index=raw.index)
    d["sex"] = raw["sex"].map({"F": "female", "M": "male"})
    d["address"] = raw["address"].map({"U": "urban", "R": "rural"})

    # Medu/Fedu: 0 none, 1 primary, 2 5th-9th grade, 3 secondary, 4 higher education
    edu = (raw["Medu"] + raw["Fedu"]) / 2
    d["parent_edu"] = pd.cut(edu, [-np.inf, 2.0, 3.0, np.inf], labels=STATES["parent_edu"]).astype(str)

    # studytime: 1 <2h, 2 2-5h, 3 5-10h, 4 >10h per week
    d["studytime"] = pd.cut(raw["studytime"], [0, 1, 2, np.inf], labels=STATES["studytime"]).astype(str)
    d["failures"] = np.where(raw["failures"] > 0, "some", "none")
    d["absences"] = pd.cut(raw["absences"], [-np.inf, 0, 4, np.inf], labels=STATES["absences"]).astype(str)
    d["higher_ed"] = raw["higher"].astype(str).str.strip().str.lower()

    # weekly-weighted alcohol use: 5 weekdays + 2 weekend days, each scored 1-5
    alcohol = (raw["Dalc"] * 5 + raw["Walc"] * 2) / 7
    d["alcohol"] = np.where(alcohol > 2.0, "high", "low")
    d["goout"] = pd.cut(raw["goout"], [0, 2, 3, 5], labels=STATES["goout"]).astype(str)

    if include_g1:
        d["g1"] = pd.cut(raw["G1"], [-np.inf, 9, 13, np.inf], labels=STATES["g1"]).astype(str)

    d["risk"] = np.where(raw["G3"] < PASS_MARK, "at_risk", "ok")

    for col in d.columns:
        bad = sorted(set(d[col].astype(str)) - set(STATES[col]))
        if bad:
            raise ValueError(f"column {col!r} has values outside {STATES[col]}: {bad}")
    return d


def make_dataset(
    csv_path: str | Path | None = None,
    synthetic: bool = False,
    include_g1: bool = False,
    cache_dir: str | Path | None = "data/raw",
    seed: int = 0,
) -> pd.DataFrame:
    """Load (or synthesise) the data and return the discretised table."""
    if synthetic:
        from .synthetic import make_raw_students

        raw = make_raw_students(seed=seed)
    else:
        raw = load_raw(csv_path, cache_dir)
    return discretise(raw, include_g1=include_g1)


def labels(data: pd.DataFrame) -> np.ndarray:
    """1 for at-risk students, 0 otherwise."""
    return (data["risk"] == "at_risk").to_numpy().astype(int)
