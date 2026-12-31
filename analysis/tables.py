"""Collect the outputs of the experiments into the result tables of the paper (written to results/)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.evaluation import POINT_NAMES, TOLERANCE
from cfmenus.setting import OUTPUTS
from cfmenus.utils import DATASET_NAMES, ROOT, SETTINGS, setting_name

RESULTS = ROOT / "results"
SETTING = ["dataset", "split", "learner"]
KEY_POINTS = ("A20/99", "G50/199")
COPIED = {  # outputs/<folder>/<table>.csv -> results/<folder>/<table>.csv
    "retraining_laws": ("joint_risk", "margin_shift"),
    "priority_sensitivity": ("comparators", "priorities", "default_composition", "default_example"),
    "alternative_costs": ("fixed_costs", "weighted_costs", "beneficiary_changes"),
    "new_calibration_banks": ("counts", "savings", "risk", "issuance_check", "limits", "option_sizes"),
    "full_pipeline_retraining": ("selection", "original_menus", "matched_calibration", "four_banks", "menus"),
}


def collect(name):
    """One main-evaluation table of all settings, with dataset names and operating points."""
    frame = pd.concat([pd.read_csv(OUTPUTS / setting_name(*s) / f"{name}.csv") for s in SETTINGS], ignore_index=True)
    frame["dataset"] = frame.dataset.map(DATASET_NAMES)
    if "policy" in frame:
        points = [POINT_NAMES[key] for key in zip(frame.policy, frame.cap, frame.calibration_B)]
        frame.insert(3, "operating_point", points)
        frame = frame.drop(columns=["policy", "cap", "calibration_B"])
    return frame


def operating_points(per_query, paired):
    """Availability and DIRECT-RSC outcomes over all eligible query-setting instances."""
    rows = []
    for name in POINT_NAMES.values():
        pairs, decisions = paired[paired.operating_point == name], per_query[per_query.operating_point == name]
        issued = decisions.groupby("method").issued.sum()
        cheaper = int((pairs.cost_saving > TOLERANCE).sum())
        rows.append({"operating_point": name, "eligible": len(pairs), "empty_pool": int((pairs.pool_size == 0).sum()),
                     "uncertified": int(((pairs.pool_size > 0) & ~pairs.issued).sum()), "issued": int(pairs.issued.sum()),
                     "issued_SC": issued["SC"], "larger_menu": int((pairs.menu_gain > 0).sum()),
                     "more_patterns": int((pairs.pattern_gain > 0).sum()), "cheaper": cheaper,
                     "cheaper_percent": 100 * cheaper / len(pairs)})
    return pd.DataFrame(rows)


def settings_table(summary, gains, paired_summary):
    """Issuance, beneficiaries, saving magnitudes and joint risk of every setting and operating point."""
    index = [*SETTING, "operating_point"]
    saving = gains[gains.gain_metric == "cost_saving"].set_index(index)
    direct, rsc = (summary[summary.method == m].set_index(index) for m in ("DIRECT", "RSC"))
    difference = paired_summary.set_index(index)
    return pd.DataFrame({
        "eligible": saving.eligible_queries, "issued": saving.common_issued_queries, "cheaper": saving.strict_gain_queries,
        "mean_saving_issued": saving.mean_gain_common_issued, "mean_saving_cheaper": saving.mean_positive_gain,
        "median_saving_cheaper": saving.median_positive_gain, "largest_saving": saving.maximum_gain,
        "RSC_mean_least_cost": rsc.mean_cost_issued,
        "DIRECT_risk": 100 * direct.mean_joint_failure_issued, "DIRECT_low": 100 * direct.risk_ci_low,
        "DIRECT_high": 100 * direct.risk_ci_high, "increment": 100 * difference.risk_difference,
        "increment_low": 100 * difference.risk_ci_low, "increment_high": 100 * difference.risk_ci_high,
        "identical_menus": difference.structural_equality,
    }).reset_index()


def saving_magnitudes(table):
    """Ranges over the six settings of every dataset at the two key operating points."""
    rows = []
    for point in KEY_POINTS:
        for dataset in DATASET_NAMES.values():
            part = table[(table.operating_point == point) & (table.dataset == dataset)]
            issuing = part[part.issued > 0]
            rows.append({"operating_point": point, "dataset": dataset,
                         **{k: int(part[k].sum()) for k in ("eligible", "issued", "cheaper")},
                         "mean_saving_low": part.mean_saving_cheaper.min(), "mean_saving_high": part.mean_saving_cheaper.max(),
                         "largest_saving": part.largest_saving.max(),
                         "RSC_cost_low": issuing.RSC_mean_least_cost.min(), "RSC_cost_high": issuing.RSC_mean_least_cost.max(),
                         "increment_low": issuing.increment.min(), "increment_high": issuing.increment.max(),
                         "lower_endpoint_above_zero": int((issuing.increment_low > 0).sum()),
                         "issuing_settings": len(issuing)})
    return pd.DataFrame(rows)


def ten_rules(summary):
    """Issued instances of every rule and classification of its cohorts against the 5% target."""
    classes = summary.risk_classification.where(summary.issued_queries > 0, "ABSTAINED")
    table = pd.crosstab(summary.method, classes)
    table.insert(0, "issued", summary.groupby("method").issued_queries.sum())
    return table.loc[summary.method.unique()].reset_index()


def transitions(changes):
    """Issuance at two operating points and the change of the least cost on common recipients."""
    columns = ["both", "first_only", "second_only", "neither", "cost_decreases", "cost_increases"]
    return changes.groupby(["comparison", "method"], sort=False)[columns].sum().reset_index()


def matched_totals(matched):
    """Original counts and counts after calibration under each law, summed over all settings."""
    metrics = ["issued", "larger", "cheaper"]
    columns = [f"original_{m}" for m in metrics] + metrics
    return matched.groupby(["point", "law"], sort=False)[columns].sum().reset_index()


def menu_changes(menus):
    """Size and full-pipeline risk of the DIRECT menus before and after matched calibration."""
    index = [*SETTING, "point", "change"]
    return menus.groupby(index, sort=False).agg(
        menus=("query", "size"), original_size=("original_size", "mean"), matched_size=("matched_size", "mean"),
        original_QT_risk=("original_QT_risk", "mean"), matched_QT_risk=("matched_QT_risk", "mean")).reset_index()


def write(name, frame):
    path = RESULTS / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")


if __name__ == "__main__":
    per_query, paired = collect("per_query"), collect("paired_direct_rsc")
    summary, gains, paired_summary = (collect(n) for n in ("summary", "strict_gain_summary", "paired_direct_rsc_summary"))
    by_setting = settings_table(summary, gains, paired_summary)
    folder = "main_evaluation"
    write(f"{folder}/operating_points", operating_points(per_query, paired))
    write(f"{folder}/settings", by_setting)
    write(f"{folder}/saving_magnitudes", saving_magnitudes(by_setting))
    write(f"{folder}/rules_by_setting", summary)
    write(f"{folder}/ten_rules", ten_rules(summary))
    write(f"{folder}/gains_by_setting", gains)
    write(f"{folder}/direct_rsc_by_query", paired)
    write(f"{folder}/transitions", transitions(collect("operating_point_changes")))
    for name in ("weight_sensitivity", "rejected_pools", "risk_targets", "two_bank_agreement", "operating_point_changes"):
        write(f"{folder}/{name}", collect(name))
    for folder, names in COPIED.items():
        for name in names:
            write(f"{folder}/{name}", pd.read_csv(OUTPUTS / folder / f"{name}.csv"))
    pipeline = OUTPUTS / "full_pipeline_retraining"
    write("full_pipeline_retraining/matched_totals", matched_totals(pd.read_csv(pipeline / "matched_calibration.csv")))
    write("full_pipeline_retraining/menu_changes", menu_changes(pd.read_csv(pipeline / "menus.csv")))
    write("simulation", pd.read_csv(OUTPUTS / "simulation.csv"))
    print("tables written to", RESULTS)
