"""Simulation of the certification rules under retraining laws with an exactly known menu risk."""
import hashlib
import json
import math
from fractions import Fraction

import numpy as np
import pandas as pd

from .rules import tolerance_rank
from .statistics import exact_binomial_interval

METHODS = ("DIRECT", "RSC", "SC", "NESTED_BINARY")
SEED = 20261116
SEED_LABEL = "ESSENTIAL_SYNTHETIC_V1"
CANDIDATES = 20


def scenarios():
    """The 28 scenarios.

    Candidate c has original margin m_c and scale s_c; a retrained model gives the margin m_c - s_c * U_c.
    With probability rho all candidates of a model share one U; otherwise the U_c are independent.
    U is uniform on [0, 1] (continuous) or on {0, 1/4, 1/2, 3/4, 1} (discrete).
    """
    rows = []

    def add(name, marginal, rho, margins, scales, stream=None):
        rows.append({"scenario": name, "stream": stream or name, "marginal": marginal, "rho": Fraction(rho),
                     "margins": [Fraction(m) for m in margins], "scales": [Fraction(s) for s in scales]})

    ratios = [["999/1000"] * 20, ["49/50"] * 20, ["949/1000"] * 20, ["949/1000"] * 10 + ["999/1000"] * 10]
    for rho, label in (("0", "0"), ("1/2", "half"), ("1", "1")):
        for index, ratio in enumerate(ratios, 1):
            add(f"main_continuous_c{index:02d}_rho_{label}", "continuous", rho,
                [Fraction(3, 8) * Fraction(r) for r in ratio], ["3/8"] * 20)
        add(f"main_discrete_rho_{label}", "discrete", rho, ["3/32", "3/16", "9/32", "3/8", "7/16"] * 4, ["3/8"] * 20)
        for index, scale in enumerate(("3/8", "7/16", "9/16"), 1):
            add(f"unstable_scale_{index}_rho_{label}", "continuous", rho, ["7/16"] * 19 + ["1/16"],
                ["3/8"] * 19 + [scale], stream=f"unstable_paired_rho_{label}")
    add("focus_top_unstable", "continuous", "0", ["2/5"] + ["3/10"] * 19, ["1/2"] + ["1/4"] * 19)
    add("focus_exact_target", "continuous", "1", ["19/40"] * 20, ["1/2"] * 20)
    add("focus_discrete_tie", "discrete", "1", ["3/8"] * 20, ["3/8"] * 20)
    add("focus_safe_unequal_margins", "continuous", "0", ["2/5"] + ["1/10"] * 19, ["3/10"] + ["9/100"] * 19)
    return rows


def draw_uniforms(scenario, first, stop, B):
    """Independent calibration banks first, ..., stop - 1; every bank has its own seed."""
    banks = []
    for index in range(first, stop):
        key = json.dumps([SEED_LABEL, SEED, scenario["stream"], index], separators=(",", ":"))
        digest = hashlib.sha256(key.encode()).hexdigest()
        rng = np.random.default_rng(np.random.SeedSequence([int(digest[i:i + 8], 16) for i in range(0, 64, 8)]))
        common = rng.random(B) < float(scenario["rho"])
        if scenario["marginal"] == "continuous":
            shared, independent = rng.random(B), rng.random((B, CANDIDATES))
        else:
            shared, independent = rng.integers(0, 5, B) / 4, rng.integers(0, 5, (B, CANDIDATES)) / 4
        banks.append(np.where(common[:, None], shared[:, None], independent))
    return np.asarray(banks)


def exact_risk(scenario, accepted):
    """Exact probability that at least one accepted candidate fails."""
    survival = []
    for position in np.flatnonzero(accepted):
        threshold = scenario["margins"][position] / scenario["scales"][position]
        if scenario["marginal"] == "continuous":
            survival.append(min(Fraction(1), max(Fraction(0), threshold)))
        else:
            survival.append(Fraction(sum(Fraction(i, 4) < threshold for i in range(5)), 5))
    return 1 - (scenario["rho"] * min(survival) + (1 - scenario["rho"]) * math.prod(survival))


def certify_banks(scenario, uniforms, alpha=0.05, delta=0.05):
    """Accepted candidates (banks x methods x candidates).

    NESTED_BINARY searches the nested menus directly for the largest one with enough failure-free models.
    It must reproduce DIRECT.
    """
    margin = np.array([float(m) for m in scenario["margins"]])
    scale = np.array([float(s) for s in scenario["scales"]])
    future = margin - uniforms * scale
    drop = margin - future
    n, B, K = uniforms.shape
    rank = tolerance_rank(B, alpha, delta)
    accepted = np.zeros((n, len(METHODS), K), dtype=bool)
    if rank is None:
        return accepted
    scores = (np.where(future <= 0, margin, -1.0).max(axis=2), np.minimum(margin, drop).max(axis=2), drop.max(axis=2))
    for j, score in enumerate(scores):
        accepted[:, j] = margin > np.partition(score, rank - 1, axis=1)[:, rank - 1][:, None]
    active = np.ones(n, dtype=bool)
    for value in sorted(set(margin), reverse=True):
        menu = margin >= value
        active &= (future[:, :, menu] <= 0).any(axis=2).sum(axis=1) <= B - rank
        accepted[active, 3] = menu
    return accepted


def simulate(scenario, repetitions=10000, B=99, alpha=0.05, delta=0.05, chunk=1000):
    """Issuance, unsafe issuance and mean menu size of every method over independent calibration banks."""
    size, unsafe, known = [], [], {}
    for first in range(0, repetitions, chunk):
        uniforms = draw_uniforms(scenario, first, min(first + chunk, repetitions), B)
        accepted = certify_banks(scenario, uniforms, alpha, delta)
        size.append(accepted.sum(axis=2))
        flags = np.zeros(size[-1].shape, dtype=bool)
        for position in zip(*np.nonzero(size[-1])):
            menu = accepted[position]
            key = menu.tobytes()
            if key not in known:
                known[key] = exact_risk(scenario, menu) > Fraction(str(alpha))
            flags[position] = known[key]
        unsafe.append(flags)
    size, unsafe = np.concatenate(size), np.concatenate(unsafe)
    rows = []
    for j, method in enumerate(METHODS):
        issued, bad = int((size[:, j] > 0).sum()), int(unsafe[:, j].sum())
        low, high = exact_binomial_interval(bad, repetitions)
        given = (bad / issued, *exact_binomial_interval(bad, issued)) if issued else (np.nan,) * 3
        rows.append({"scenario": scenario["scenario"], "method": method, "banks": repetitions, "issued": issued,
                     "unsafe": bad, "issuance": issued / repetitions, "unsafe_issuance": bad / repetitions,
                     "unsafe_issuance_lower": low, "unsafe_issuance_upper": high, "unsafe_given_issued": given[0],
                     "unsafe_given_issued_lower": given[1], "unsafe_given_issued_upper": given[2],
                     "mean_menu_size": float(size[:, j].mean())})
    return pd.DataFrame(rows)
