"""Synthetic students with the same raw schema as the UCI data.

For tests and smoke runs only. Numbers produced from this data say nothing
about real students and must never be reported as results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_raw_students(n: int = 649, seed: int = 0, rural_penalty: float = 0.0) -> pd.DataFrame:
    """Generate ``n`` fake students.

    ``rural_penalty`` lowers final grades of rural students directly, which gives
    the fairness audit a known effect to find in tests.
    """
    rng = np.random.default_rng(seed)
    sex = rng.choice(["F", "M"], n, p=[0.58, 0.42])
    address = rng.choice(["U", "R"], n, p=[0.70, 0.30])
    female = sex == "F"
    rural = (address == "R").astype(float)

    base_edu = rng.normal(2.4 - 0.5 * rural, 1.0, n)
    medu = np.clip(np.rint(base_edu + rng.normal(0, 0.6, n)), 0, 4).astype(int)
    fedu = np.clip(np.rint(base_edu + rng.normal(0, 0.6, n)), 0, 4).astype(int)
    edu = (medu + fedu) / 2
    ability = rng.normal(0, 1, n)

    studytime = np.clip(np.rint(1.9 + 0.35 * female + 0.15 * (edu - 2.5) + rng.normal(0, 0.7, n)), 1, 4).astype(int)
    p_fail = 1 / (1 + np.exp(-(-2.4 - 0.35 * (edu - 2.5) - 0.5 * ability)))
    failures = (rng.random(n) < p_fail).astype(int) * rng.integers(1, 3, n)
    p_higher = 1 / (1 + np.exp(-(2.4 + 0.5 * (edu - 2.5) + 0.5 * ability)))
    higher = np.where(rng.random(n) < p_higher, "yes", "no")

    dalc = np.clip(np.rint(1 + np.abs(rng.normal(0, 0.9, n)) + 0.6 * (~female)), 1, 5).astype(int)
    walc = np.clip(dalc + rng.integers(0, 3, n), 1, 5).astype(int)
    goout = np.clip(np.rint(3 + rng.normal(0, 1.1, n) + 0.2 * (~female)), 1, 5).astype(int)
    absences = np.minimum(rng.poisson(0.9 * np.exp(0.9 + 0.2 * (goout - 3) + 0.25 * (dalc - 1))), 30)

    latent = (
        12.0 + 2.2 * ability + 0.8 * (studytime - 2) - 1.8 * (failures > 0)
        - 0.07 * absences - 0.8 * (higher == "no") - rural_penalty * rural
    )

    def grade(noise: float) -> np.ndarray:
        return np.clip(np.rint(latent + rng.normal(0, noise, n)), 0, 20).astype(int)

    return pd.DataFrame(
        {
            "sex": sex, "address": address, "Medu": medu, "Fedu": fedu,
            "studytime": studytime, "failures": failures, "absences": absences,
            "higher": higher, "Dalc": dalc, "Walc": walc, "goout": goout,
            "G1": grade(1.0), "G2": grade(1.1), "G3": grade(1.3),
        }
    )
