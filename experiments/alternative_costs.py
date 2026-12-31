"""Savings of DIRECT over RSC under seven fixed costs and 1,000 random feature weightings.

Menus are certified before any cost is used, so only the ordering of the accepted
candidates changes. Requires the outputs of steps 1 and 2.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.costs import COSTS, WEIGHT_DRAWS, candidate_costs, feature_scales, least_cost, random_weights
from cfmenus.data import feature_names
from cfmenus.setting import OUTPUTS, load_setting
from cfmenus.utils import DATASET_NAMES, DATASETS, parse_settings, read_json

TOLERANCE = 1e-12
POINTS = {("ARCHIVED_POOL", 20, 99): "A20/99", ("REGENERATED_POLICY", 50, 199): "G50/199",
          ("CONSTRAINED_PROFILE", 50, 199): "C50/199"}


def compare(setting, weights):
    """One row per query and operating point; costs and selections of the DIRECT and RSC menus."""
    scales, rows, weighted = feature_scales(setting), [], []
    decisions = read_json(setting["folder"] / "decisions.json")
    for query, decision in zip(setting["queries"], decisions):
        for cell in decision["cells"]:
            point = POINTS.get((cell["policy"], cell["cap"], cell["calibration_B"]))
            if point is None:
                continue
            menus = [np.asarray(cell["methods"][rule]["accepted"], dtype=bool) for rule in ("DIRECT", "RSC")]
            row = {"point": point, "dataset": DATASET_NAMES[setting["dataset"]], "split": setting["split"],
                   "learner": setting["learner"], "query": query["query_id"], "issued": bool(menus[0].any()),
                   "larger": bool(menus[0].sum() > menus[1].sum())}
            rows.append(row)
            if not row["issued"]:
                continue
            pool = query["pools"][cell["policy"]][:cell["cap"]]
            costs, base = candidate_costs(setting, scales, query["factual"], pool)
            sparsity = [c["sparsity"] for c in pool]
            for code in COSTS:
                direct, rsc = (least_cost(costs[code], sparsity, menu) for menu in menus)
                row[f"{code}_direct"], row[f"{code}_rsc"] = costs[code][direct], costs[code][rsc]
                row[f"{code}_options"] = (int(direct), int(rsc))
            total = base @ weights.T
            weighted.append(np.stack([total[menu].min(axis=0) for menu in menus]))
    return rows, weighted


def groups(frame):
    for point in POINTS.values():
        for dataset in ("All", *DATASET_NAMES.values()):
            yield point, dataset, frame[(frame.point == point) & ((dataset == "All") | (frame.dataset == dataset))]


def summarize_fixed(frame):
    rows = []
    for point, dataset, part in groups(frame):
        issued = part[part.issued]
        saving = {c: issued[f"{c}_rsc"] - issued[f"{c}_direct"] for c in COSTS}
        baseline = saving["C0"] > TOLERANCE
        for code in COSTS:
            cheaper = saving[code] > TOLERANCE
            relative = (saving[code] / issued[f"{code}_rsc"])[cheaper]
            rows.append({"point": point, "dataset": dataset, "cost": code, "eligible": len(part),
                         "issued": len(issued), "larger": int(part.larger.sum()), "cheaper": int(cheaper.sum()),
                         "relative_median_cheaper": relative.median(), "relative_mean_cheaper": relative.mean(),
                         "relative_max": relative.max(), "kept": int((cheaper & baseline).sum()),
                         "lost": int((~cheaper & baseline).sum()), "gained": int((cheaper & ~baseline).sum())})
    return pd.DataFrame(rows)


def beneficiary_changes(frame):
    """Queries whose status as a beneficiary of DIRECT differs from the status under C0."""
    rows, issued = [], frame[frame.issued]
    for code in COSTS[1:]:
        new, old = ((issued[f"{c}_rsc"] - issued[f"{c}_direct"]) > TOLERANCE for c in (code, "C0"))
        changed = issued.loc[new != old, ["point", "dataset", "split", "learner", "query"]]
        rows.append(changed.assign(cost=code, change=np.where(new[new != old], "gained", "lost")))
    return pd.concat(rows, ignore_index=True)


def summarize_weighted(frame, weighted):
    """Observed percentiles over the weight draws."""
    issued = frame[frame.issued].reset_index(drop=True)
    saving = weighted[:, 1] - weighted[:, 0]
    baseline = ((issued.C0_rsc - issued.C0_direct) > TOLERANCE).to_numpy()[:, None]
    rows = []
    for point, dataset, part in groups(issued):
        won, base = saving[part.index] > TOLERANCE, baseline[part.index]
        for name, count in {"cheaper": won.sum(0), "kept": (won & base).sum(0), "lost": (~won & base).sum(0),
                            "gained": (won & ~base).sum(0)}.items():
            quantiles = np.percentile(count, [5, 50, 95], method="inverted_cdf")
            rows.append({"point": point, "dataset": dataset, "quantity": name, "issued": len(part),
                         "draws": WEIGHT_DRAWS, **dict(zip(("p5", "p50", "p95"), quantiles)),
                         "min": count.min(), "max": count.max()})
    return pd.DataFrame(rows)


def run(settings):
    weights = random_weights({d: len(feature_names(DATASETS[d])) for d in DATASET_NAMES})
    rows, weighted = [], []
    for identity in settings:
        new_rows, new_weighted = compare(load_setting(*identity), weights[identity[0]])
        rows += new_rows
        weighted += new_weighted
    frame = pd.DataFrame(rows)
    return {"fixed_costs": summarize_fixed(frame), "beneficiary_changes": beneficiary_changes(frame),
            "weighted_costs": summarize_weighted(frame, np.stack(weighted))}


if __name__ == "__main__":
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    folder = OUTPUTS / "alternative_costs"
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in run(args.settings).items():
        table.to_csv(folder / f"{name}.csv", index=False)
