#!/usr/bin/env python3
"""
Helper functions for simulating the synthetic practical data.

This keeps the data-generation logic separate from the notebooks,
so that:
- notebooks stay readable, and
- the same simulation can be reused elsewhere if needed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_practical_data(seed: int = 11088) -> pd.DataFrame:
    """
    Simulate a small dataset mimicking the Part 2 practicals.

    Creates:
    - sex (F/M)
    - age (years)
    - coffee_arm: low / medium / high
    - cereal_arm: bran / cornflakes / muesli
    - food_arm: apple / biscuit / yoghurt
    - bp_change: change in blood pressure (mmHg)
    - glucose: postprandial blood glucose (mmol/L)
    - appetite_vas: appetite VAS (0–100)
    - insulin: postprandial insulin (mU/L); log-normal, so mean > median
    - snacks_24h: number of snacks eaten in the 24 h after the test food;
      a count (Poisson)

    Parameters
    ----------
    seed : int, optional
        Random seed for reproducibility (default: 11088).

    Returns
    -------
    df : pandas.DataFrame
        Simulated dataset with one row per participant.
    """
    rng = np.random.default_rng(seed)

    n = 180

    sex = rng.choice(["F", "M"], size=n, p=[0.6, 0.4])
    age = rng.normal(21, 2, n).round()

    coffee_arm = rng.choice(["low", "medium", "high"], size=n, p=[0.33, 0.33, 0.34])
    cereal_arm = rng.choice(["bran", "cornflakes", "muesli"], size=n)
    food_arm = rng.choice(["apple", "biscuit", "yoghurt"], size=n)

    # Simulate outcomes with small arm-specific shifts
    bp_change = (
        rng.normal(0, 5, n)
        + (coffee_arm == "high") * 3
        - (coffee_arm == "low") * 1
    )

    glucose = (
        rng.normal(5.0, 0.5, n)
        + (cereal_arm == "cornflakes") * 0.7
        - (cereal_arm == "muesli") * 0.3
    )

    appetite = (
        rng.normal(60, 15, n)
        - (food_arm == "apple") * 10
        + (food_arm == "biscuit") * 5
    )
    appetite = np.clip(appetite, 0, 100)

    # The two outcomes below are drawn last so that the columns above stay
    # identical to earlier versions of the workbook.

    # Insulin: log-normal (right-skewed, strictly positive). Cornflakes give a
    # larger response than bran. The effect is multiplicative on the raw scale,
    # i.e. additive on the log scale.
    log_shift = (
        (cereal_arm == "cornflakes") * 0.4
        - (cereal_arm == "bran") * 0.2
    )
    insulin = np.exp(rng.normal(np.log(40) + log_shift, 0.5, n))

    # Snacks in the next 24 h: a count (Poisson); apple lowers and biscuit
    # raises the rate.
    rate = 2.0 * np.exp(-0.5 * (food_arm == "apple") + 0.3 * (food_arm == "biscuit"))
    snacks_24h = rng.poisson(rate)

    df = pd.DataFrame({
        "sex": sex,
        "age": age,
        "coffee_arm": coffee_arm,
        "cereal_arm": cereal_arm,
        "food_arm": food_arm,
        "bp_change": bp_change,
        "glucose": glucose,
        "appetite_vas": appetite,
        "insulin": insulin,
        "snacks_24h": snacks_24h,
    })

    return df


# Sampling times (minutes) for the postprandial glucose time course
GLUCOSE_TIMES = [0, 15, 30, 45, 60, 90, 120]


def simulate_glucose_curves(seed: int = 11088, n_per_arm: int = 20) -> pd.DataFrame:
    """
    Simulate postprandial blood glucose time courses (long format).

    Each participant eats one of three cereals and has glucose (mmol/L)
    measured at GLUCOSE_TIMES. The curve rises to a peak at about 30-45
    minutes and returns towards baseline; cornflakes give the highest peak
    and bran the lowest.

    Returns
    -------
    curves : pandas.DataFrame
        Columns: id, cereal_arm, time_min, glucose_mmol_l
        (one row per participant and time point).
    """
    rng = np.random.default_rng(seed)
    t = np.array(GLUCOSE_TIMES, dtype=float)
    peak_height = {"bran": 1.0, "muesli": 1.4, "cornflakes": 2.2}

    rows = []
    pid = 0
    for arm, height in peak_height.items():
        for _ in range(n_per_arm):
            pid += 1
            baseline = rng.normal(5.0, 0.4)
            h = height * rng.lognormal(0, 0.2)
            peak_time = rng.normal(40, 5)
            # Gamma-like rise and fall, scaled so the maximum equals h
            shape = (t / peak_time) * np.exp(1 - t / peak_time)
            glucose = baseline + h * shape + rng.normal(0, 0.15, t.size)
            for ti, gi in zip(t, glucose):
                rows.append({"id": pid, "cereal_arm": arm,
                             "time_min": int(ti), "glucose_mmol_l": gi})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Metadata describing the simulated practical dataset
# ---------------------------------------------------------------------

VARIABLES = pd.DataFrame(
    [
        {"variable": "sex",          "type": "categorical", "description": "Participant sex (F/M)"},
        {"variable": "age",          "type": "continuous",  "description": "Age (years)"},
        {"variable": "coffee_arm",   "type": "categorical", "description": "Coffee intervention: low / medium / high"},
        {"variable": "cereal_arm",   "type": "categorical", "description": "Cereal: bran / cornflakes / muesli"},
        {"variable": "food_arm",     "type": "categorical", "description": "Test food: apple / biscuit / yoghurt"},
        {"variable": "bp_change",    "type": "continuous",  "description": "Change in blood pressure (mmHg)"},
        {"variable": "glucose",      "type": "continuous",  "description": "Postprandial blood glucose (mmol/L)"},
        {"variable": "appetite_vas", "type": "continuous",  "description": "Appetite VAS (0–100)"},
        {"variable": "insulin",      "type": "continuous",  "description": "Postprandial insulin (mU/L); right-skewed (log-normal)"},
        {"variable": "snacks_24h",   "type": "count",       "description": "Number of snacks in the 24 h after the test food (Poisson)"}
    ]
)
