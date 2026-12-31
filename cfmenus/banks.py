"""Variation of the results over independent calibration banks."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from scipy import stats

from .rules import tolerance_rank


def spread(values):
    """Mean, standard deviation, range and 95% t interval of the mean over banks."""
    x = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return {"banks": len(x), "mean": x.mean(), "sd": x.std(ddof=1) if len(x) > 1 else np.nan, "min": x.min(),
            "max": x.max(), "ci_low": x.mean() - half, "ci_high": x.mean() + half}


def prediction_interval(values):
    """95% t interval for the value of one further bank."""
    x = np.asarray(values, dtype=float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) * np.sqrt(1 + 1 / len(x))
    return x.mean() - half, x.mean() + half


def mean_jaccard(sets):
    """Mean Jaccard index over the pairs of sets that are not both empty."""
    values = [len(a & b) / len(a | b) for a, b in combinations(sets, 2) if a or b]
    return float(np.mean(values)) if values else np.nan


@lru_cache(maxsize=None)
def issuance_probability(B, total):
    """Entry x: probability that B of `total` models, x of which reject, contain at most B - k rejections."""
    allowed, everything = B - tolerance_rank(B), comb(total, B)
    return np.array([sum(comb(x, j) * comb(total - x, B - j) for j in range(min(allowed, x) + 1)) / everything
                     for x in range(total + 1)])
