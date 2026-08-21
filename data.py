"""Synthetic datasets with non-linear feature/target relationships.

Both generators return (X, y) where X has shape (n, 1) so the effect of
discretizing a single continuous feature is easy to isolate.
"""

from __future__ import annotations

import numpy as np


def piecewise_age_spend(n: int = 2000, noise: float = 8.0, seed: int = 0):
    """Age vs. spend with abrupt regime changes.

    Spending is roughly flat for minors, jumps for young adults, peaks in
    middle age, then declines after retirement. A single linear coefficient
    cannot represent these plateaus and jumps; per-bin indicator features can.
    """
    rng = np.random.default_rng(seed)
    age = rng.uniform(16, 90, size=n)
    spend = np.select(
        [age < 22, age < 35, age < 55, age < 70],
        [20.0, 90.0, 140.0, 100.0],
        default=45.0,
    )
    spend = spend + rng.normal(0.0, noise, size=n)
    return age.reshape(-1, 1), spend


def skewed_income_default(n: int = 2000, seed: int = 1):
    """Log-normally distributed income vs. a smooth non-linear risk score.

    Income is heavily right-skewed, which is exactly the situation where
    equal-width bins fail (most bins end up empty while one bin swallows
    almost every sample) and equal-frequency bins shine.
    """
    rng = np.random.default_rng(seed)
    income = rng.lognormal(mean=10.5, sigma=0.6, size=n)
    z = (np.log(income) - 10.5) / 0.6
    risk = 1.0 / (1.0 + np.exp(z)) * 100.0 + rng.normal(0.0, 3.0, size=n)
    return income.reshape(-1, 1), risk
