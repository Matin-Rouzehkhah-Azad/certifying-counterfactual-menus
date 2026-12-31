"""Sensitivity of the DIRECT-RSC comparison to the priority and to the scale of the comparator.

Three frozen priorities (original margin, proposal mean, acceptance fraction) are combined with
R^lambda, the comparator whose score subtracts lambda times the positive retrained margin; RSC is
lambda = 1 with original-margin priority. Requires step 2.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.evaluation import OPERATING_POINTS, POINT_NAMES, TOLERANCE
from cfmenus.rules import tolerance_rank
from cfmenus.setting import OUTPUTS
from cfmenus.utils import DATASET_NAMES, parse_settings, read_json, setting_name

SCALES = (0.1, 0.25, 0.5, 1, 2, 4, 10)
PRIORITIES = ("original margin", "proposal mean", "acceptance fraction")
PAST_AMOUNTS = {f"X{j}" for j in range(12, 24)}  # Default: six bill and six payment amounts
CREDIT_LIMIT = "X1"


def load_predictions(identity):
    folder = OUTPUTS / setting_name(*identity)
    return [read_json(folder / "queries.json")["queries"],
            *(np.load(folder / f"{role}.npz")["probability"] for role in ("fresh_calibration", "fresh_evaluation"))]


def priorities(pool):
    return dict(zip(PRIORITIES, (np.array([c["original_probability"] for c in pool]) - 0.5,
                                 np.array([c["proposal_mean"] for c in pool]),
                                 np.array([c["proposal_survival"] for c in pool]))))


def accept(priority, margins, scale=None):
    """Accepted candidates of R^scale, or of DIRECT when no scale is given."""
    if scale is None:
        scores = np.where(margins <= 0, priority, -np.inf).max(axis=1)
    else:
        scores = (priority - scale * np.maximum(margins, 0)).max(axis=1)
    return priority > np.sort(scores)[tolerance_rank(len(margins)) - 1]


def cheapest(pool, accepted):
    return min(np.flatnonzero(accepted), key=lambda i: (pool[i]["cost"], pool[i]["sparsity"], pool[i]["key"]))


def compare(identity, queries, calibration, evaluation):
    """One row per issued query, operating point, priority and comparator scale."""
    label, rows = dict(zip(("dataset", "split", "learner"), identity)), []
    for query in queries:
        for policy, cap, B in OPERATING_POINTS:
            pool = query["pools"][policy][:cap]
            if not pool:
                continue
            columns = [c["column"] for c in pool]
            margins, failures = calibration[:B, columns] - 0.5, evaluation[:, columns] <= 0.5
            cost = np.array([c["cost"] for c in pool])
            for name, priority in priorities(pool).items():
                direct = accept(priority, margins)
                if not direct.any():
                    continue
                for scale in SCALES:
                    other = accept(priority, margins, scale)
                    rows.append({**label, "query_id": query["query_id"],
                                 "operating_point": POINT_NAMES[policy, cap, B], "priority": name, "scale": scale,
                                 "direct_cost": cost[direct].min(), "saving": cost[other].min() - cost[direct].min(),
                                 "larger": direct.sum() > other.sum(),
                                 "risk_increment": 100 * (failures[:, direct].any(axis=1).mean()
                                                          - failures[:, other].any(axis=1).mean())})
    return rows


def summarize(frame):
    """Counts and joint-risk increments (percentage points) of DIRECT over each comparator."""
    rows = []
    for key, group in frame.groupby(["operating_point", "priority", "scale"], sort=False):
        setting_means = group.groupby(["dataset", "split", "learner"]).risk_increment.mean()
        rows.append({**dict(zip(("operating_point", "priority", "scale"), key)), "issued": len(group),
                     "larger": group.larger.sum(), "cheaper": (group.saving > TOLERANCE).sum(),
                     "mean_risk_increment": group.risk_increment.mean(),
                     "largest_setting_increment": setting_means.max(),
                     "largest_instance_increment": group.risk_increment.max()})
    return pd.DataFrame(rows)


def compare_priorities(frame):
    """Least DIRECT cost with proposal-mean priority relative to original-margin priority."""
    index, rows = ["dataset", "split", "learner", "query_id"], []
    frame = frame[frame.scale == 1]
    for (point, dataset), group in frame.groupby(["operating_point", "dataset"], sort=False):
        margin, mean = (group[group.priority == name].set_index(index).direct_cost for name in PRIORITIES[:2])
        change = (mean - margin).dropna()
        lower, higher = -change[change < -TOLERANCE], change[change > TOLERANCE]
        rows.append({"operating_point": point, "dataset": DATASET_NAMES[dataset], "issued_by_both": len(change),
                     "cheaper": len(lower), "median_saving": lower.median(), "largest_saving": lower.max(),
                     "same_cost": len(change) - len(lower) - len(higher),
                     "dearer": len(higher), "median_increase": higher.median(), "largest_increase": higher.max()})
    return pd.DataFrame(rows)


def default_composition(identity, queries, calibration, evaluation):
    """Default menus: changed variables of the least-cost DIRECT and RSC options."""
    rows, options = [], []
    for query in queries:
        for policy, cap, B in OPERATING_POINTS:
            pool = query["pools"][policy][:cap]
            if not pool:
                continue
            margins = calibration[:B, [c["column"] for c in pool]] - 0.5
            priority = priorities(pool)[PRIORITIES[0]]
            direct, rsc = accept(priority, margins), accept(priority, margins, 1)
            changed = [{f for f, v in c["profile"].items() if v != query["factual"][f]} for c in pool]
            row = {"split": identity[1], "learner": identity[2], "query_id": query["query_id"],
                   "operating_point": POINT_NAMES[policy, cap, B], "candidates": len(pool),
                   "candidates_with_past_amounts": sum(bool(c & PAST_AMOUNTS) for c in changed),
                   "candidates_with_all_past_amounts": sum(PAST_AMOUNTS <= c for c in changed),
                   "issued": bool(direct.any())}
            if direct.any():
                chosen = {"direct": cheapest(pool, direct), "rsc": cheapest(pool, rsc)}
                row["saving"] = pool[chosen["rsc"]]["cost"] - pool[chosen["direct"]]["cost"]
                for rule, i in chosen.items():
                    row[f"{rule}_past_amounts_changed"] = len(changed[i] & PAST_AMOUNTS)
                    row[f"{rule}_credit_limit_changed"] = CREDIT_LIMIT in changed[i]
                if row["saving"] > TOLERANCE and row["operating_point"] == "G50/199":
                    options += [{**{k: row[k] for k in ("split", "learner", "query_id", "saving")}, "feature": f,
                                 "current": query["factual"][f],
                                 **{f"{rule}_{part}": value for rule, i in chosen.items() for part, value in
                                    (("value", pool[i]["profile"][f]), ("cost", pool[i]["feature_costs"].get(f, 0)))}}
                                for f in sorted(PAST_AMOUNTS | {CREDIT_LIMIT}, key=lambda name: int(name[1:]))]
            rows.append(row)
    return rows, options


def median_example(options):
    """The beneficiary with the lower-median saving."""
    index = ["split", "learner", "query_id"]
    ranked = options.drop_duplicates(index).sort_values(["saving", *index])
    chosen = ranked.iloc[(len(ranked) - 1) // 2]
    return options[(options[index] == chosen[index]).all(axis=1)]


if __name__ == "__main__":
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    rows, composition, options = [], [], []
    for identity in args.settings:
        data = load_predictions(identity)
        rows += compare(identity, *data)
        if identity[0] == 350:
            extra = default_composition(identity, *data)
            composition += extra[0]
            options += extra[1]
        print(setting_name(*identity), "done", flush=True)
    folder, frame = OUTPUTS / "priority_sensitivity", pd.DataFrame(rows)
    folder.mkdir(parents=True, exist_ok=True)
    tables = {"per_query": frame, "comparators": summarize(frame), "priorities": compare_priorities(frame)}
    if composition:
        tables["default_composition"] = pd.DataFrame(composition)
    if options:
        tables["default_example"] = median_example(pd.DataFrame(options))
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
