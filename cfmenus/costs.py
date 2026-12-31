"""Alternative definitions of the modification cost, applied to fixed candidate pools and menus.

C0  sum of scaled changes (the definition used in the main experiments)
C1  number of changed features
C2  largest single scaled change
C3  sum of changes in training percentile rank
C4  C0 with monetary amounts on a signed logarithmic scale
C5  C0 scaled by the training standard deviation
C6  C0 with the six bills and the six payments of Default averaged as two blocks
C7  C0 with random feature weights, log-uniform on [1/4, 4]
"""
from __future__ import annotations

import hashlib
import json
import math
from bisect import bisect_left, bisect_right

import numpy as np

from .features import _token
from .utils import DATASET_NAMES, seed_label

COSTS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6")
BILLS = tuple(f"X{i}" for i in range(12, 18))
PAYMENTS = tuple(f"X{i}" for i in range(18, 24))
AMOUNTS = {2: (), 573: ("hoehe",), 350: ("X1", *BILLS, *PAYMENTS)}
WEIGHT_DRAWS = 1000
WEIGHT_SEED = (20261116, seed_label("new_banks"), None, None, None, "B1_WEIGHTS", None, "feature_weights")


def signed_log(value):
    return math.copysign(math.log1p(abs(value)), value)


def interquartile_range(values):
    low, high = np.quantile(np.asarray(values, dtype=float), [0.25, 0.75])
    return float(high - low)


def positive_scale(first, values):
    """The first scale if positive, otherwise the range, otherwise one."""
    spread = float(max(values) - min(values))
    return float(first) if first > 0 else spread if spread > 0 else 1.0


def percentile_rank(ordered, value):
    """Mid-rank of a value as a share of the training observations."""
    low, high = bisect_left(ordered, value), bisect_right(ordered, value)
    return (low + 0.5 * (high - low)) / len(ordered)


def feature_scales(setting):
    """Training information needed by C3, C4 and C5 for the modifiable features."""
    scales, training = {}, setting["training"]
    for f in setting["features"]:
        rule = setting["actions"].rules_[f]
        if f not in setting["actions"].mutable_ and f != "laufzeit":
            continue
        values = training[f].dropna().tolist()
        if rule["type"] == "numerical":
            scales[f] = {"ordered": sorted(values), "sd": positive_scale(np.std(np.asarray(values, float)), values)}
            if f in AMOUNTS[setting["dataset"]]:
                logs = [signed_log(v) for v in values]
                scales[f]["log"] = positive_scale(interquartile_range(logs), logs)
        elif rule["type"] == "ordered":
            ranks = rule["ordinal_ranks"]
            scales[f] = {"ordered": sorted(ranks[_token(v)] for v in values if _token(v) in ranks)}
    return scales


def feature_parts(setting, scales, factual, candidate):
    """Contribution of every changed feature to C0, C3, C4 and C5, in feature order."""
    parts = {code: {} for code in ("C0", "C3", "C4", "C5")}
    for f in setting["features"]:
        if f not in candidate["feature_costs"]:
            continue
        rule, scale = setting["actions"].rules_[f], scales.get(f)
        base = candidate["feature_costs"][f]
        old, new = factual[f], candidate["profile"][f]
        for code in parts:
            parts[code][f] = base
        if rule["type"] == "ordered":
            old, new = (rule["ordinal_ranks"][_token(v)] for v in (old, new))
        if rule["type"] in ("ordered", "numerical"):
            parts["C3"][f] = abs(percentile_rank(scale["ordered"], new) - percentile_rank(scale["ordered"], old))
        if rule["type"] == "numerical":
            parts["C5"][f] = abs(float(new) - float(old)) / scale["sd"]
            if "log" in scale:
                parts["C4"][f] = abs(signed_log(new) - signed_log(old)) / scale["log"]
    return parts


def candidate_costs(setting, scales, factual, pool):
    """Costs C0 to C6 of every candidate and the matrix of C0 contributions (candidates by features)."""
    costs = {code: np.zeros(len(pool)) for code in COSTS}
    base = np.zeros((len(pool), len(setting["features"])))
    for i, candidate in enumerate(pool):
        parts = feature_parts(setting, scales, factual, candidate)
        c0 = parts["C0"]
        costs["C0"][i] = candidate["cost"]
        costs["C1"][i] = len(c0)
        costs["C2"][i] = max(c0.values())
        for code in ("C3", "C4", "C5"):
            costs[code][i] = sum(parts[code].values())
        costs["C6"][i] = candidate["cost"]
        if setting["dataset"] == 350:
            other = [v for f, v in c0.items() if f not in BILLS + PAYMENTS]
            costs["C6"][i] = sum(other + [sum(c0.get(f, 0.0) for f in block) / 6 for block in (BILLS, PAYMENTS)])
        base[i] = [c0.get(f, 0.0) for f in setting["features"]]
    return costs, base


def random_weights(feature_counts):
    """Feature weights 4^U with U uniform on [-1, 1]; one row per draw and one block per dataset."""
    seed = int.from_bytes(hashlib.sha256(json.dumps(WEIGHT_SEED).encode()).digest()[:16], "little")
    uniform = np.random.Generator(np.random.PCG64(seed)).uniform(-1.0, 1.0, (WEIGHT_DRAWS, sum(feature_counts.values())))
    ends = np.cumsum([feature_counts[d] for d in DATASET_NAMES])
    return dict(zip(DATASET_NAMES, np.split(4.0 ** uniform, ends[:-1], axis=1)))


def least_cost(cost, sparsity, accepted):
    """Least-cost accepted candidate; ties are resolved by the number of changes and the pool order."""
    return min(np.flatnonzero(accepted), key=lambda i: (cost[i], sparsity[i], i))
