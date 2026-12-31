"""Graded limits on feasible changes: L1 (strict), L2 (moderate) and L3 (wide).

Adult: more education and different weekly hours. SGC: a smaller loan, a longer duration
and a better savings category. All other features keep their current value.
"""
from __future__ import annotations

from itertools import product
from math import inf, isfinite

import numpy as np

from .models import score_positive
from .search import _candidate, encode

LEVELS = ("L1", "L2", "L3")
FEATURES = {2: ("education-num", "hours-per-week"), 573: ("hoehe", "laufzeit", "sparkont")}
# Adult: education levels up, change in weekly hours, both may increase together.
# SGC: added months, savings categories up.
LIMITS = {2: {"L1": (2, 10, False), "L2": (4, 20, False), "L3": (inf, inf, True)},
          573: {"L1": (12, 0), "L2": (24, 1), "L3": (inf, inf)}}
MAXIMUM_HOURS = 60
KNOWN_SAVINGS = (2, 3, 4, 5)
POOL_SIZE = 50


def training_values(setting):
    """Observed training values of every changeable feature, in increasing order."""
    return {f: sorted({float(v) for v in setting["training"][f] if isfinite(float(v))})
            for f in FEATURES[setting["dataset"]]}


def allowed_combinations(dataset, factual, values, level):
    """Value combinations inside a limit, without the current one."""
    current = tuple(float(factual[f]) for f in FEATURES[dataset])
    limit = LIMITS[dataset][level]
    if dataset == 2:
        education, hours = current
        if not all(map(isfinite, current)):
            return []
        up, width, both = limit
        lists = [[v for v in values["education-num"] if 0 < v - education <= up],
                 [v for v in values["hours-per-week"]
                  if v != hours and abs(v - hours) <= width and 1 <= v <= MAXIMUM_HOURS]]
    else:
        amount, duration, savings = current
        whole = all(isfinite(v) and v == int(v) for v in (amount, duration))
        if not whole or duration <= 0:
            return []
        months, codes = limit
        lists = [[v for v in values["hoehe"] if v < amount and v == int(v)],
                 [v for v in values["laufzeit"] if 0 < v - duration <= months and v == int(v)],
                 [v for v in values["sparkont"] if savings in KNOWN_SAVINGS and v in KNOWN_SAVINGS
                  and 0 < v - savings <= codes]]
    combinations = [c for c in product(*([now, *new] for now, new in zip(current, lists))) if c != current]
    if dataset == 2 and not both:
        combinations = [c for c in combinations if not (c[0] > education and c[1] > hours)]
    return combinations


def limited_pools(setting, query, values):
    """Ranked pools of at most 50 candidates for the three limits, and the search counts.

    L3 contains L2 and L2 contains L1, so the widest set is scored once and then restricted.
    """
    factual, names = query["factual"], FEATURES[setting["dataset"]]
    inside = {level: allowed_combinations(setting["dataset"], factual, values, level) for level in LEVELS}
    combinations, pool = inside["L3"], []
    if combinations:
        profiles = [{**factual, **{f: type(factual[f])(v) for f, v in zip(names, c)}} for c in combinations]
        X = encode(setting, profiles)
        original = score_positive(setting["original"], X)
        valid = np.flatnonzero(original > 0.5)
        if len(valid):
            proposal = np.column_stack([score_positive(m, X[valid]) for m in setting["proposals"]])
            pool = [(combinations[i], _candidate(setting, factual, profiles[i], original[i], row))
                    for i, row in zip(valid, proposal)]
            pool.sort(key=lambda c: (-c[1]["proposal_survival"], -c[1]["proposal_mean"], c[1]["cost"], c[1]["key"]))
    pools, counts = {}, {}
    for level in LEVELS:
        members = set(inside[level])
        accepted = [candidate for combination, candidate in pool if combination in members]
        pools[level] = [dict(c) for c in accepted[:POOL_SIZE]]
        counts[level] = {"permitted": len(members), "accepted": len(accepted), "retained": len(pools[level])}
    return pools, counts
