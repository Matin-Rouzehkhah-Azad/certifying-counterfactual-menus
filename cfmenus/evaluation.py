"""Decisions at every operating point and their evaluation on fresh retrained models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta

from .rules import RULES, decide
from .statistics import (classify_interval, cohort_risk_interval, exact_binomial_interval,
                         paired_difference_interval, signed_paired_interval)
from .utils import CONFIG

TOLERANCE = 1e-12
POINT = ["policy", "cap", "calibration_B"]
# Candidate policy, pool size K and calibration size B.
OPERATING_POINTS = (("ARCHIVED_POOL", 20, 99), ("ARCHIVED_POOL", 20, 199), ("REGENERATED_POLICY", 20, 199),
                    ("REGENERATED_POLICY", 50, 199), ("CONSTRAINED_PROFILE", 50, 199), ("ARCHIVED_POOL", 100, 199))
POINT_NAMES = dict(zip(OPERATING_POINTS, ("A20/99", "A20/199", "G20/199", "G50/199", "C50/199", "A100/199")))
COMPARISONS = (
    ("budget", ("ARCHIVED_POOL", 20, 99), ("ARCHIVED_POOL", 20, 199)),
    ("generation", ("ARCHIVED_POOL", 20, 199), ("REGENERATED_POLICY", 20, 199)),
    ("regenerated_cap", ("REGENERATED_POLICY", 20, 199), ("REGENERATED_POLICY", 50, 199)),
    ("archived_cap", ("ARCHIVED_POOL", 20, 199), ("ARCHIVED_POOL", 100, 199)),
    ("alternative_action_policy", ("REGENERATED_POLICY", 50, 199), ("CONSTRAINED_PROFILE", 50, 199)),
)
RISK_TARGETS = tuple((policy, cap, 199, alpha) for policy, cap in
                     (("ARCHIVED_POOL", 20), ("ARCHIVED_POOL", 100), ("REGENERATED_POLICY", 50))
                     for alpha in (0.02, 0.10))


def decide_cell(query, bank, policy, cap, B, start=0, alpha=None):
    """Decisions of the ten rules for one query from calibration models start+1, ..., start+B."""
    cfg = CONFIG["evaluation"]
    pool = query["pools"][policy][:cap]
    columns = [c["column"] for c in pool]
    return decide(pool, bank[start:start + B, columns], alpha or cfg["alpha"], cfg["delta"],
                  cfg["proposal_survival_threshold"])


def decide_all(queries, calibration):
    """Decisions at the six operating points, made before any evaluation model is used."""
    return [{"query_id": q["query_id"],
             "cells": [{"policy": p, "cap": k, "calibration_B": b, "methods": decide_cell(q, calibration, p, k, b)}
                       for p, k, b in OPERATING_POINTS]} for q in queries]


def describe_menu(query, policy, cap, decision, evaluation):
    """Content, least cost and evaluation failures of one menu."""
    pool = query["pools"][policy][:cap]
    accepted = np.flatnonzero(decision["accepted"])
    menu = [pool[i] for i in accepted]
    issued = bool(menu)
    selected = pool[decision["selected_index"]] if issued else None
    never = np.zeros(len(evaluation), dtype=bool)
    return {
        "issued": issued, "menu": menu, "selected": selected, "ids": frozenset(c["key"] for c in menu),
        "size": len(menu), "cost": selected["cost"] if issued else None,
        "patterns": len({tuple(c["change_pattern"]) for c in menu}),
        "failures": np.any(evaluation[:, [c["column"] for c in menu]] <= 0.5, axis=1) if issued else never,
        "selected_failures": evaluation[:, selected["column"]] <= 0.5 if issued else never,
    }


def mean_risk(losses):
    """Average failure over issued queries with a 95% interval over whole retrained models."""
    if not losses:
        return None, None, None
    loss = np.asarray(losses, dtype=float).mean(axis=0)
    interval = exact_binomial_interval(int(loss.sum()), len(loss)) if len(losses) == 1 else cohort_risk_interval(loss)
    return float(loss.mean()), *interval


def gain_summary(values, eligible, served):
    gains = np.asarray(values, dtype=float)
    positive = gains[gains > TOLERANCE]

    def statistic(function, sample):
        return float(function(sample)) if len(sample) else None

    return {"eligible_queries": eligible, "common_issued_queries": served, "strict_gain_queries": len(positive),
            "strict_gain_fraction_all_eligible": len(positive) / eligible,
            "strict_gain_fraction_common_issued": len(positive) / served if served else None,
            "mean_gain_common_issued": statistic(np.mean, gains),
            "median_gain_common_issued": statistic(np.median, gains),
            "mean_positive_gain": statistic(np.mean, positive),
            "median_positive_gain": statistic(np.median, positive), "maximum_gain": statistic(np.max, gains)}


def policy_features(setting, policy):
    from .search import CONSTRAINED_FEATURES
    if policy == "CONSTRAINED_PROFILE":
        return CONSTRAINED_FEATURES[setting["dataset"]]
    return tuple(f for f in setting["features"] if f in setting["actions"].mutable_)


def weighted_cost(menu, feature, multiplier=2.0):
    """Least menu cost when one feature receives a larger weight."""
    return min((c["cost"] + (multiplier - 1) * c["feature_costs"].get(feature, 0.0) for c in menu), default=None)


def evaluate(setting, decisions, evaluation):
    """Per-query records, summaries of every rule and paired DIRECT-RSC comparisons."""
    n, alpha = len(evaluation), CONFIG["evaluation"]["alpha"]
    label = {"dataset": setting["dataset"], "split": setting["split"], "learner": setting["learner"]}
    records, pairs, weights, screens = [], [], [], []
    losses, selected_losses, paired_losses = {}, {}, {}
    for query, decision in zip(setting["queries"], decisions):
        for cell in decision["cells"]:
            point = (cell["policy"], cell["cap"], cell["calibration_B"])
            pool = query["pools"][point[0]][:point[1]]
            base = {**label, "query_id": query["query_id"], **dict(zip(POINT, point)), "pool_size": len(pool)}
            menus = {rule: describe_menu(query, point[0], point[1], cell["methods"][rule], evaluation) for rule in RULES}
            for rule, menu in menus.items():
                low, high = exact_binomial_interval(int(menu["failures"].sum()), n) if menu["issued"] else (None, None)
                records.append({
                    **base, "method": rule, "issued": menu["issued"], "menu_size": menu["size"],
                    "distinct_action_patterns": menu["patterns"], "minimum_cost": menu["cost"],
                    "joint_failures": int(menu["failures"].sum()) if menu["issued"] else None,
                    "joint_failure": float(menu["failures"].mean()) if menu["issued"] else None,
                    "risk_ci_low": low, "risk_ci_high": high,
                    "risk_classification": classify_interval(low, high, alpha),
                    "selected_failure": float(menu["selected_failures"].mean()) if menu["issued"] else None})
                if menu["issued"]:
                    losses.setdefault((*point, rule), []).append(menu["failures"])
                    selected_losses.setdefault((*point, rule), []).append(menu["selected_failures"])
            direct, rsc = menus["DIRECT"], menus["RSC"]
            issued, identical = direct["issued"], direct["ids"] == rsc["ids"]
            if issued:
                paired_losses.setdefault(point, []).append((direct["failures"], rsc["failures"], identical))
            empty = np.empty((n, 0))
            interval = paired_difference_interval(direct["failures"] if issued else empty,
                                                  rsc["failures"] if issued else empty,
                                                  structurally_identical=identical)
            pairs.append({**base, "issued": issued, "cost_saving": rsc["cost"] - direct["cost"] if issued else None,
                          "menu_gain": direct["size"] - rsc["size"],
                          "pattern_gain": direct["patterns"] - rsc["patterns"], **interval})
            for feature in policy_features(setting, point[0]):
                costs = [weighted_cost(menu["menu"], feature) for menu in (direct, rsc)]
                weights.append({**base, "weight_feature": feature, "issued": issued,
                                "cost_saving": costs[1] - costs[0] if issued else None})
            if pool and not issued:  # one-sided simultaneous screen of the candidates of a rejected pool
                failures = (evaluation[:, [c["column"] for c in pool]] <= 0.5).sum(axis=0)
                upper = [1.0 if k == n else beta.ppf(1 - 0.05 / len(pool), int(k) + 1, n - int(k)) for k in failures]
                screens.append({**base, "candidates_supported_below_target": int(np.sum(np.asarray(upper) <= alpha)),
                                "minimum_candidate_failure": float(failures.min() / n)})
    frame, pair_frame, weight_frame = pd.DataFrame(records), pd.DataFrame(pairs), pd.DataFrame(weights)
    summary, paired_summary, gains, weight_summary = [], [], [], []
    for key, group in frame.groupby([*POINT, "method"], sort=True):
        issued = group[group.issued]
        risk, low, high = mean_risk(losses.get(key, []))
        chosen, chosen_low, chosen_high = mean_risk(selected_losses.get(key, []))
        summary.append({
            **label, **dict(zip([*POINT, "method"], key)), "eligible_queries": len(group),
            "issued_queries": len(issued), "issuance_rate": len(issued) / len(group),
            "mean_menu_issued": issued.menu_size.mean() if len(issued) else None,
            "mean_cost_issued": issued.minimum_cost.astype(float).mean() if len(issued) else None,
            "mean_patterns_issued": issued.distinct_action_patterns.mean() if len(issued) else None,
            "mean_joint_failure_issued": risk, "risk_ci_low": low, "risk_ci_high": high,
            "risk_classification": classify_interval(low, high, alpha),
            "mean_selected_failure_issued": chosen, "selected_ci_low": chosen_low, "selected_ci_high": chosen_high})
    for key, group in pair_frame.groupby(POINT, sort=True):
        base, served = {**label, **dict(zip(POINT, key))}, paired_losses.get(key, [])
        columns = [np.column_stack([v[i] for v in served]) if served else np.empty((n, 0)) for i in (0, 1)]
        paired_summary.append({**base, "eligible_queries": len(group), **paired_difference_interval(
            *columns, structurally_identical=all(v[2] for v in served))})
        for metric in ("cost_saving", "menu_gain", "pattern_gain"):
            gains.append({**base, "gain_metric": metric,
                          **gain_summary(group.loc[group.issued, metric], len(group), len(served))})
    for key, group in weight_frame.groupby([*POINT, "weight_feature"], sort=True):
        issued = group[group.issued]
        weight_summary.append({**label, **dict(zip([*POINT, "weight_feature"], key)),
                               **gain_summary(issued.cost_saving, len(group), len(issued))})
    return {"per_query": frame, "summary": pd.DataFrame(summary), "paired_direct_rsc": pair_frame,
            "paired_direct_rsc_summary": pd.DataFrame(paired_summary), "strict_gain_summary": pd.DataFrame(gains),
            "weight_sensitivity": pd.DataFrame(weight_summary), "rejected_pools": pd.DataFrame(screens)}


def compare_operating_points(setting, decisions, evaluation):
    """Changes between two operating points for the queries served at both."""
    label = {"dataset": setting["dataset"], "split": setting["split"], "learner": setting["learner"]}
    rows = []
    for name, first, second in COMPARISONS:
        for rule in ("DIRECT", "RSC"):
            counts, common = dict.fromkeys(("both", "first_only", "second_only", "neither"), 0), []
            for query, decision in zip(setting["queries"], decisions):
                cells = {tuple(c[k] for k in POINT): c["methods"][rule] for c in decision["cells"]}
                a, b = (describe_menu(query, point[0], point[1], cells[point], evaluation) for point in (first, second))
                state = {(1, 1): "both", (1, 0): "first_only", (0, 1): "second_only"}.get(
                    (a["issued"], b["issued"]), "neither")
                counts[state] += 1
                if state == "both":
                    common.append((a, b))
            row = {**label, "comparison": name, "method": rule, "eligible_queries": len(decisions), **counts,
                   "availability_change": (counts["second_only"] - counts["first_only"]) / len(decisions)}
            for metric in ("cost", "size", "patterns"):
                change = np.asarray([b[metric] - a[metric] for a, b in common], dtype=float)
                row.update({f"{metric}_change_mean": change.mean() if common else None,
                            f"{metric}_decreases": int((change < -TOLERANCE).sum()),
                            f"{metric}_increases": int((change > TOLERANCE).sum())})
            for kind, loss in (("joint", "failures"), ("selected", "selected_failures")):
                a, b = ([pair[i][loss] for pair in common] for i in (0, 1))
                same = all((x["ids"] == y["ids"]) if kind == "joint" else (x["selected"]["key"] == y["selected"]["key"])
                           for x, y in common)
                empty = np.empty((len(evaluation), 0))
                interval = signed_paired_interval(np.column_stack(b) if b else empty, np.column_stack(a) if a else empty, same)
                row.update({f"{kind}_{k}": v for k, v in interval.items()})
            rows.append(row)
    return pd.DataFrame(rows)


def other_risk_targets(setting, calibration, evaluation):
    """Menus certified for risk targets of 2% and 10%."""
    label = {"dataset": setting["dataset"], "split": setting["split"], "learner": setting["learner"]}
    rows = []
    for policy, cap, B, alpha in RISK_TARGETS:
        decisions = [decide_cell(q, calibration, policy, cap, B, alpha=alpha) for q in setting["queries"]]
        for rule in RULES:
            menus = [describe_menu(q, policy, cap, d[rule], evaluation) for q, d in zip(setting["queries"], decisions)]
            served = [m for m in menus if m["issued"]]
            risk, low, high = mean_risk([m["failures"] for m in served])
            rows.append({**label, "policy": policy, "cap": cap, "calibration_B": B, "alpha": alpha, "method": rule,
                         "eligible_queries": len(menus), "issued_queries": len(served),
                         "mean_cost": np.mean([m["cost"] for m in served]) if served else None,
                         "mean_menu": np.mean([m["size"] for m in served]) if served else None,
                         "joint_risk": risk, "joint_ci_low": low, "joint_ci_high": high})
    return pd.DataFrame(rows)


def two_bank_agreement(setting, calibration):
    """Agreement of the primary decisions obtained from two disjoint banks of 99 models."""
    label = {"dataset": setting["dataset"], "split": setting["split"], "learner": setting["learner"]}
    point, rows = ("ARCHIVED_POOL", 20, 99), []
    banks = [[decide_cell(q, calibration, *point, start=start) for q in setting["queries"]] for start in (0, 99)]
    for rule in ("DIRECT", "RSC"):
        pairs = [(a[rule], b[rule]) for a, b in zip(*banks)]
        issued = [(any(a["accepted"]), any(b["accepted"])) for a, b in pairs]
        rows.append({**label, "method": rule, "eligible_queries": len(pairs), "both": issued.count((True, True)),
                     "first_only": issued.count((True, False)), "second_only": issued.count((False, True)),
                     "neither": issued.count((False, False)),
                     "identical_menus": sum(a["accepted"] == b["accepted"] for a, b in pairs)})
    return pd.DataFrame(rows)
