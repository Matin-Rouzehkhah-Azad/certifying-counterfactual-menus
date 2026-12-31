"""Query selection, candidate generation and candidate pools.

Candidates and their order depend only on the factual profile, the training supports,
the original model and the proposal models; calibration and evaluation models are never used.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .features import _token
from .models import score_positive
from .utils import CONFIG, jsonable, keyed_seed, make_key, rng_from_key, seed_label, stable_hash

POLICIES = ("ARCHIVED_POOL", "REGENERATED_POLICY", "CONSTRAINED_PROFILE")
CONSTRAINED_FEATURES = {2: ("education-num", "hours-per-week"), 573: ("hoehe", "laufzeit"), 350: ("X1",)}


def encode(setting, profiles):
    frame = pd.DataFrame(profiles, columns=setting["features"])
    if frame.empty:
        return np.zeros((0, setting["preprocessor"].n_features_out_))
    return setting["preprocessor"].transform(frame)


def select_queries(setting, original):
    """Held-out profiles rejected by the original model; a random 100 when more are available."""
    probability = score_positive(original, setting["X_heldout"])
    eligible = np.flatnonzero(probability <= 0.5)
    limit = CONFIG["first_stage"]["query_limit"]
    if len(eligible) > limit:
        key = make_key(setting["dataset"], setting["split"], setting["learner"], "Q0", "QUERY_SELECTION",
                       None, None, "query_selection")
        eligible = np.sort(rng_from_key(key).choice(eligible, size=limit, replace=False))
    rows = setting["heldout"].iloc[eligible]
    return [{"query_id": row.row_id, "original_probability": float(p),
             "factual": {f: jsonable(row[f]) for f in setting["features"]}}
            for (_, row), p in zip(rows.iterrows(), probability[eligible])]


def feature_costs(setting, factual, profile):
    """Normalized change of every modified feature; their sum is the modification cost."""
    costs = {}
    for f in setting["actions"].changed_features(factual, profile):
        rule = setting["actions"].rules_[f]
        if rule["type"] == "numerical":
            value = abs(float(profile[f]) - float(factual[f])) / rule["scale"]
        elif rule["type"] == "ordered":
            ranks = rule["ordinal_ranks"]
            value = abs(ranks[_token(profile[f])] - ranks[_token(factual[f])]) / rule["ordinal_denominator"]
        else:
            value = 1.0
        costs[f] = float(value)
    return costs


def change_pattern(setting, factual, profile):
    """Changed features with their direction, for example ['hours-per-week:+']."""
    pattern = []
    for f in setting["actions"].changed_features(factual, profile):
        rule = setting["actions"].rules_[f]
        if rule["type"] == "ordered":
            ranks = rule["ordinal_ranks"]
            direction = "+" if ranks[_token(profile[f])] > ranks[_token(factual[f])] else "-"
        elif rule["type"] == "numerical":
            direction = "+" if float(profile[f]) > float(factual[f]) else "-"
        else:
            direction = f"{_token(factual[f])}->{_token(profile[f])}"
        pattern.append(f"{f}:{direction}")
    return sorted(pattern)


def _candidate(setting, factual, profile, original_probability, proposal_probability, cost=None):
    costs = feature_costs(setting, factual, profile)
    return {"profile": profile, "original_probability": float(original_probability),
            "proposal_mean": float(np.mean(proposal_probability)),
            "proposal_survival": float(np.mean(proposal_probability > 0.5)),
            "feature_costs": costs, "cost": float(sum(costs.values())) if cost is None else cost,
            "sparsity": len(costs), "changed_features": sorted(costs),
            "change_pattern": change_pattern(setting, factual, profile), "key": stable_hash(profile)}


def first_stage_pool(setting, query, original, proposals):
    """Random search over one to three feature changes, ranked by the mean proposal margin."""
    limits = CONFIG["first_stage"]
    features, actions, factual = setting["features"], setting["actions"], query["factual"]
    alternatives = actions.alternatives(factual)
    available = [f for f in features if alternatives.get(f)]
    rng = rng_from_key(make_key(setting["dataset"], setting["split"], setting["learner"], "Q0",
                                "CANDIDATE_GENERATION", None, query["query_id"], "candidate_generation"))
    retained, seen, attempts = [], set(), 0
    while available and attempts < limits["attempt_limit"] and len(retained) < limits["retained_candidates"]:
        pending, capacity = [], limits["retained_candidates"] - len(retained)
        while len(pending) < capacity and attempts < limits["attempt_limit"]:
            attempts += 1
            size = int(rng.integers(1, min(limits["changed_feature_limit"], len(available)) + 1))
            profile = dict(factual)
            for position in sorted(rng.choice(len(available), size=size, replace=False).tolist()):
                values = alternatives[available[position]]
                profile[available[position]] = jsonable(values[int(rng.integers(0, len(values)))])
            identity = stable_hash([profile[f] for f in features])
            if identity in seen:
                continue
            seen.add(identity)
            if actions.is_feasible(factual, profile):
                pending.append((attempts, profile))
        if pending:
            probability = score_positive(original, encode(setting, [p for _, p in pending]))
            retained += [(a, p, q) for (a, p), q in zip(pending, probability) if q > 0.5]
    if not retained:
        return []
    X = encode(setting, [p for _, p, _ in retained])
    probability = np.column_stack([score_positive(model, X) for model in proposals])
    margin = (probability - 0.5).mean(axis=1)
    pool = [(-margin[i], actions.cost(factual, p), a, _candidate(setting, factual, p, q, probability[i],
                                                                 actions.cost(factual, p)))
            for i, (a, p, q) in enumerate(retained)]
    return [entry[3] for entry in sorted(pool, key=lambda entry: entry[:3])]


def _uniform_below(rng, upper):
    """Unbiased integer draw that also covers ranges larger than 64 bits."""
    bits = (upper - 1).bit_length()
    if not bits:
        return 0
    while True:
        value = int.from_bytes(rng.bytes((bits + 7) // 8), "little") & ((1 << bits) - 1)
        if value < upper:
            return value


def _grid_positions(total, budget, rng):
    """Uniform positions without replacement; Floyd sampling when the grid exceeds 64 bits."""
    if total <= budget:
        return np.arange(total)
    if total <= np.iinfo(np.int64).max:
        return np.sort(rng.choice(total, size=budget, replace=False))
    selected = set()
    for last in range(total - budget, total):
        value = _uniform_below(rng, last + 1)
        selected.add(last if value in selected else value)
    return sorted(selected)


def _finite(value):
    return value is not None and not pd.isna(value) and np.isfinite(float(value))


def _supports(setting, factual, policy):
    """Factual value and permitted replacements of each feature that a policy may change."""
    actions = setting["actions"]
    alternatives = actions.alternatives(factual)
    if policy == "REGENERATED_POLICY":
        return {f: [factual[f], *alternatives[f]] for f in sorted(alternatives)}
    limits = {
        "education-num": lambda new, old: 0 < new - old <= 2,
        "hours-per-week": lambda new, old: abs(new - old) <= 10 and 1 <= new <= 60,
        "hoehe": lambda new, old: new < old,
        "laufzeit": lambda new, old: old < new <= old + 12,
        "X1": lambda new, old: new > old,
    }
    supports = {}
    for f in CONSTRAINED_FEATURES[setting["dataset"]]:
        values = actions.support_[f] if setting["dataset"] == 573 else alternatives.get(f, [])
        old = factual[f]
        supports[f] = [old, *(v for v in values if _finite(old) and limits[f](float(v), float(old)))]
    return supports


def _permitted(setting, factual, profile, policy):
    if setting["dataset"] == 573 and policy == "CONSTRAINED_PROFILE":
        return all(_finite(factual[f]) for f in CONSTRAINED_FEATURES[573])
    if not setting["actions"].is_feasible(factual, profile):
        return False
    if setting["dataset"] == 2 and policy == "CONSTRAINED_PROFILE":
        education, hours = CONSTRAINED_FEATURES[2]
        if not (_finite(factual[education]) and _finite(factual[hours])):
            return False
        return not (profile[education] > factual[education] and profile[hours] > factual[hours])
    return True


def policy_profiles(setting, query, policy):
    """At most 2,000 distinct modified profiles drawn from the grid of permitted values."""
    cfg, factual = CONFIG["evaluation"], query["factual"]
    supports = _supports(setting, factual, policy)
    sizes = [len(values) for values in supports.values()]
    rng = np.random.default_rng(keyed_seed(cfg["master_seed"], seed_label("evaluation"), setting["dataset"],
                                           setting["split"], setting["learner"], query["query_id"], policy, "proposal"))
    profiles = []
    for position in _grid_positions(math.prod(sizes), cfg["proposal_budget"], rng):
        profile, value = dict(factual), int(position)
        for f, values in reversed(list(supports.items())):
            value, digit = divmod(value, len(values))
            profile[f] = values[digit]
        if setting["actions"].changed_features(factual, profile) and _permitted(setting, factual, profile, policy):
            profiles.append(profile)
    return profiles


def policy_pool(setting, query, policy, original, proposals):
    """Candidates of a policy ranked by proposal survival, mean proposal probability and cost."""
    profiles = policy_profiles(setting, query, policy)
    if not profiles:
        return []
    X = encode(setting, profiles)
    probability = score_positive(original, X)
    valid = np.flatnonzero(probability > 0.5)
    if not len(valid):
        return []
    proposal = np.column_stack([score_positive(model, X[valid]) for model in proposals])
    pool = [_candidate(setting, query["factual"], profiles[i], probability[i], row)
            for i, row in zip(valid, proposal)]
    pool.sort(key=lambda c: (-c["proposal_survival"], -c["proposal_mean"], c["cost"], c["key"]))
    return pool[:CONFIG["evaluation"]["pool_cap"]]


def index_profiles(queries):
    """Number the distinct candidate profiles; each candidate stores its column in the prediction banks.

    Pools of the graded action limits come last, so that adding them leaves the other columns unchanged.
    """
    columns, profiles = {}, []
    for limited in (False, True):
        for query in queries:
            for name, pool in query["pools"].items():
                if (name in ("L1", "L2", "L3")) != limited:
                    continue
                for candidate in pool:
                    if candidate["key"] not in columns:
                        columns[candidate["key"]] = len(profiles)
                        profiles.append(candidate["profile"])
                    candidate["column"] = columns[candidate["key"]]
    return profiles
