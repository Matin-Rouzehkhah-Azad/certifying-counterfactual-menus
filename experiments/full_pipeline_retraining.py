"""Menus when every retraining repeats the encoding and the model selection.

Laws: Q0 is the retraining law of the main evaluation, QT repeats the whole pipeline and QP uses the
rows and seeds of QT with the original encoding and parameters. Requires steps 1 and 2. The draws are
saved one by one, so an interrupted run continues where it stopped.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.evaluation import POINT_NAMES, TOLERANCE, decide_cell
from cfmenus.pipeline import ROLES, paired_law_difference, retrain
from cfmenus.setting import OUTPUTS, load_setting
from cfmenus.statistics import classify_interval, paired_difference_interval, summarize_menu_failures
from cfmenus.utils import CONFIG, DATASET_NAMES, parse_settings, setting_name

CALIBRATION = CONFIG["full_pipeline"]["calibration_models"]
METHODS = ("DIRECT", "RSC", "SC")


def fit_draws(setting, threads):
    """Calibration draws followed by evaluation draws: predictions under QT and QP, and the records."""
    folder = setting["folder"] / "full_pipeline"
    folder.mkdir(exist_ok=True)
    QT, QP, records = [], [], []
    for role, size in ROLES.items():
        for draw in range(1, size + 1):
            path = folder / f"{role.lower()}_{draw:03d}.npz"
            if not path.exists():
                a, b, record = retrain(setting, role, draw, threads)
                np.savez_compressed(path, QT=a, QP=b, record=json.dumps(record))
            saved = np.load(path)
            QT.append(saved["QT"])
            QP.append(saved["QP"])
            records.append(json.loads(str(saved["record"])))
    return {"QT": np.stack(QT), "QP": np.stack(QP)}, pd.DataFrame(records)


def menus(queries, bank, point, start=0):
    """Accepted prediction-bank columns of every query and method, and the saving of DIRECT over RSC."""
    policy, cap, B = point
    out = []
    for query in queries:
        pool, decision = query["pools"][policy][:cap], decide_cell(query, bank, policy, cap, B, start)
        row = {m: [pool[i]["column"] for i in np.flatnonzero(decision[m]["accepted"])] for m in METHODS}
        costs = [pool[decision[m]["selected_index"]]["cost"] if row[m] else np.nan for m in ("DIRECT", "RSC")]
        out.append({**row, "larger": len(row["DIRECT"]) > len(row["RSC"]), "cheaper": costs[1] - costs[0] > TOLERANCE})
    return out


def failures(decisions, method, fails):
    """Models x issued queries: True if at least one option of the menu fails."""
    columns = [fails[:, d[method]].any(axis=1) for d in decisions if d[method]]
    return np.stack(columns, axis=1) if columns else np.zeros((len(fails), 0), dtype=bool)


def risk(matrix, prefix=""):
    result = summarize_menu_failures(matrix)
    return {f"{prefix}risk": result["risk"], f"{prefix}low": result["lower"], f"{prefix}high": result["upper"],
            f"{prefix}class": classify_interval(result["lower"], result["upper"])}


def counts(decisions):
    return {"issued": sum(bool(d["DIRECT"]) for d in decisions), "larger": sum(d["larger"] for d in decisions),
            "cheaper": sum(d["cheaper"] for d in decisions)}


def change(before, after):
    if not before or not after:
        return "new" if after else "withdrawn"
    a, b = set(before), set(after)
    return "same" if a == b else "smaller" if b < a else "larger" if a < b else "mixed"


def analyse(setting, original_bank, original_evaluation, banks):
    """Original menus under each law, and menus certified again with banks from the matching law."""
    label = {"dataset": DATASET_NAMES[setting["dataset"]], "learner": setting["learner"], "split": setting["split"]}
    fails = {"Q0": original_evaluation <= 0.5, **{law: bank[CALIBRATION:] <= 0.5 for law, bank in banks.items()}}
    tables = {name: [] for name in ("original_menus", "matched_calibration", "four_banks", "menus")}
    for point, name in POINT_NAMES.items():
        original = menus(setting["queries"], original_bank, point)
        for method in METHODS:
            matrix = {law: failures(original, method, f) for law, f in fails.items()}
            row = {**label, "point": name, "method": method, "menus": matrix["QT"].shape[1]}
            for law in matrix:
                row.update(risk(matrix[law], f"{law}_"))
            if row["menus"]:
                row.update(paired_law_difference(matrix["QT"], matrix["QP"]))
            tables["original_menus"].append(row)
        issued = [d for d in original if d["DIRECT"]]
        for law, f in fails.items():
            if issued:
                gap = paired_difference_interval(failures(issued, "DIRECT", f), failures(issued, "RSC", f),
                                                 structurally_identical=not any(d["larger"] for d in issued))
                tables["original_menus"][-3].update({f"{law}_excess_over_RSC": gap["risk_difference"],
                                                     f"{law}_excess_low": gap["risk_ci_low"],
                                                     f"{law}_excess_high": gap["risk_ci_high"]})
        for law, bank in banks.items():
            matched = menus(setting["queries"], bank, point)
            row = {**label, "point": name, "law": law, **{f"original_{k}": v for k, v in counts(original).items()},
                   **counts(matched)}
            for method in METHODS:
                row.update(risk(failures(matched, method, fails[law]), f"{method}_"))
            tables["matched_calibration"].append(row)
            for k in range(4):  # four disjoint banks, each evaluated on the draws of the other three
                start, others = k * CALIBRATION, np.ones(4 * CALIBRATION, dtype=bool)
                others[start:start + CALIBRATION] = False
                again = menus(setting["queries"], bank, point, start)
                loss = failures(again, "DIRECT", bank[:4 * CALIBRATION][others] <= 0.5)
                tables["four_banks"].append({**label, "point": name, "law": law, "bank": k + 1, **counts(again),
                                             "DIRECT_risk": loss.mean() if loss.size else np.nan})
            if law == "QT":
                for query, before, after in zip(setting["queries"], original, matched):
                    if before["DIRECT"] or after["DIRECT"]:
                        row = {**label, "point": name, "query": query["query_id"],
                               "original_size": len(before["DIRECT"]), "matched_size": len(after["DIRECT"]),
                               "change": change(before["DIRECT"], after["DIRECT"])}
                        for title, menu in (("original", before["DIRECT"]), ("matched", after["DIRECT"])):
                            if menu:
                                loss = fails["QT"][:, menu].any(axis=1, keepdims=True)
                                row.update(risk(loss, f"{title}_QT_"))
                        tables["menus"].append(row)
    return tables


def describe_selection(setting, records):
    """How often another configuration is chosen, and held-out discrimination."""
    return {"dataset": DATASET_NAMES[setting["dataset"]], "learner": setting["learner"], "split": setting["split"],
            "draws": len(records), "changed_share": (records.chosen != records.original).mean(),
            **{f"chosen_{i}": int((records.chosen == i).sum()) for i in range(1, 9)},
            "auroc_QT": records.auroc_QT.mean(), "auroc_QP": records.auroc_QP.mean(),
            "draws_with_dropped_category": int((records.dropped_categories > 0).sum())}


if __name__ == "__main__":
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    tables = {"selection": []}
    for identity in args.settings:
        setting = load_setting(*identity)
        original, evaluation = (np.load(setting["folder"] / f"{role}.npz")["probability"]
                                for role in ("fresh_calibration", "fresh_evaluation"))
        banks, records = fit_draws(setting, args.threads)
        for name, rows in analyse(setting, original, evaluation, banks).items():
            tables.setdefault(name, []).extend(rows)
        tables["selection"].append(describe_selection(setting, records))
        print(setting_name(*identity), "done", flush=True)
    folder = OUTPUTS / "full_pipeline_retraining"
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
