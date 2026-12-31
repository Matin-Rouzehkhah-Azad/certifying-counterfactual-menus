"""Certification rules and uncertified comparison rules for one candidate pool.

All probabilities refer to the favourable class; a probability of exactly 0.5 is a failure.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom

JOINT_RULES = ("DIRECT", "RSC", "SC")
RULES = ("DIRECT", "RSC", "SC", "PW", "BF", "DIRECT_PROPOSAL",
         "CHEAPEST_SINGLE", "HIGH_MARGIN_SINGLE", "PROPOSAL_95_SINGLE", "TOP_PROPOSAL_SINGLE")


def tolerance_rank(B, alpha=0.05, delta=0.05):
    """Smallest one-based k with P[Bin(B, 1 - alpha) >= k] <= delta, or None if no such k exists."""
    ranks = np.flatnonzero(binom.sf(np.arange(B), B, 1 - alpha) <= delta)
    return int(ranks[0]) + 1 if len(ranks) else None


def certify(original_probability, calibration_probability, alpha=0.05, delta=0.05):
    """Accepted-candidate masks of DIRECT, RSC, SC, PW and BF.

    original_probability has shape (K,), calibration_probability has shape (B, K).
    DIRECT, RSC and SC use the same order statistic of three different scores.
    """
    p0 = np.asarray(original_probability, dtype=float)
    p = np.asarray(calibration_probability, dtype=float)
    B, K = p.shape
    if len(p0) != K or not np.isfinite(p).all() or np.any(p0 <= 0.5):
        raise ValueError("Expected a complete B-by-K bank and candidates accepted by the original model")
    if K == 0:
        return {rule: np.zeros(0, dtype=bool) for rule in ("DIRECT", "RSC", "SC", "PW", "BF")}
    rank = tolerance_rank(B, alpha, delta)
    m0, margins = p0 - 0.5, p - 0.5
    deterioration = m0 - margins
    scores = {
        "DIRECT": np.max(np.where(margins <= 0, m0, -1.0), axis=1),
        "RSC": np.max(np.minimum(m0, deterioration), axis=1),
        "SC": np.max(deterioration, axis=1),
    }
    accepted = {}
    for rule, score in scores.items():
        threshold = np.sort(score)[rank - 1] if rank is not None else np.inf
        accepted[rule] = m0 > threshold
    pointwise = np.sort(deterioration, axis=0)[rank - 1] if rank is not None else np.full(K, np.inf)
    accepted["PW"] = m0 - pointwise > 0
    survivals = (margins > 0).sum(axis=0)
    accepted["BF"] = binom.sf(survivals - 1, B, 1 - alpha) <= delta / K
    return accepted


def nested_menu(priority, calibration_probability, alpha=0.05, delta=0.05):
    """Largest certified upper level set of a priority; tied candidates enter together."""
    priority = np.asarray(priority, dtype=float)
    p = np.asarray(calibration_probability, dtype=float)
    accepted = np.zeros(len(priority), dtype=bool)
    rank = tolerance_rank(len(p), alpha, delta)
    if rank is None:
        return accepted
    for cutoff in sorted(set(priority), reverse=True):
        mask = priority >= cutoff
        if int(np.any(p[:, mask] <= 0.5, axis=1).sum()) > len(p) - rank:
            break
        accepted = mask
    return accepted


def decide(pool, calibration_probability, alpha=0.05, delta=0.05, survival_threshold=0.95):
    """Menus and least-cost selections of the ten rules.

    pool is an ordered list of candidates with original_probability, proposal_mean,
    proposal_survival, cost and sparsity. Returns rule -> {"accepted", "selected_index"}.
    """
    p0 = np.asarray([c["original_probability"] for c in pool], dtype=float)
    cost = [c["cost"] for c in pool]
    sparsity = [c["sparsity"] for c in pool]
    mean = np.asarray([c["proposal_mean"] for c in pool], dtype=float)

    def cheapest(indices):
        return min(indices, key=lambda i: (cost[i], sparsity[i], i))

    masks = certify(p0, calibration_probability, alpha, delta)
    masks["DIRECT_PROPOSAL"] = nested_menu(mean, calibration_probability, alpha, delta)
    everyone = range(len(pool))
    stable = [i for i in everyone if pool[i]["proposal_survival"] >= survival_threshold]
    singles = {
        "CHEAPEST_SINGLE": cheapest(everyone) if pool else None,
        "HIGH_MARGIN_SINGLE": min(everyone, key=lambda i: (-p0[i], cost[i], i)) if pool else None,
        "PROPOSAL_95_SINGLE": cheapest(stable) if stable else None,
        "TOP_PROPOSAL_SINGLE": min(everyone, key=lambda i: (-mean[i], cost[i], sparsity[i], i)) if pool else None,
    }
    for rule, index in singles.items():
        masks[rule] = np.arange(len(pool)) == (-1 if index is None else index)
    result = {}
    for rule in RULES:
        chosen = np.flatnonzero(masks[rule])
        result[rule] = {"accepted": masks[rule].tolist(),
                        "selected_index": int(cheapest(chosen)) if len(chosen) else None}
    return result
