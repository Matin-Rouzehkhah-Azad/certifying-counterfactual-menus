"""Certified menus when the retraining law changes (Adult and SGC, first split, 20 candidates).

Q0 is the class-stratified bootstrap; Q1 lowers the favourable training share, Q2 gives older rows
more weight and Q3 doubles the minimum leaf size. Menus certified under Q0 are evaluated under every
law, and menus are certified again with 99 models from each changed law. Requires step 1.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.evaluation import mean_risk
from cfmenus.models import first_stage_model, law_model
from cfmenus.rules import certify
from cfmenus.setting import AGE, OUTPUTS, load_setting, prediction_bank
from cfmenus.utils import DATASET_NAMES, LEARNERS, setting_name

LAWS = ("Q1", "Q2", "Q3")
METHODS = ("DIRECT", "RSC", "SC")
POOL_SIZE, CALIBRATION, EVALUATION = 20, 99, 100


def fit_banks(setting, threads):
    """Calibration and evaluation predictions of all candidate profiles under every law."""
    path = setting["folder"] / "retraining_laws.npz"
    if path.exists():
        return dict(np.load(path))
    X, y, params = setting["X_train"], setting["y_train"], setting["parameters"]
    dataset, learner = setting["dataset"], setting["learner"]
    age = setting["training"][AGE[dataset]].to_numpy(dtype=float)

    def bank(law, role, size):
        return prediction_bank(setting, lambda b: law_model(X, y, age, params, dataset, learner, law, role, b, threads),
                               range(1, size + 1))

    banks = {
        "Q0_calibration": prediction_bank(
            setting, lambda b: first_stage_model(X, y, params, dataset, 1, learner, "PRIMARY_CALIBRATION", b, threads),
            range(1, CALIBRATION + 1)),
        "Q0_evaluation": bank("Q0", "SENSITIVITY_EVALUATION", EVALUATION),
    }
    for law in LAWS:
        banks[f"{law}_calibration"] = bank(law, "LAW_CALIBRATION", CALIBRATION)
        banks[f"{law}_evaluation"] = bank(law, "LAW_EVALUATION", EVALUATION)
    np.savez_compressed(path, **banks)
    return banks


def certified_menus(setting, bank):
    """Prediction-bank columns of the menus of every query and method."""
    menus = []
    for query in setting["queries"]:
        pool = query["pools"]["ARCHIVED_POOL"][:POOL_SIZE]
        columns = np.array([c["column"] for c in pool], dtype=int)
        masks = certify([c["original_probability"] for c in pool], bank[:, columns])
        menus.append({m: columns[masks[m]] for m in METHODS})
    return menus


def analyse(setting, banks):
    label = {"dataset": DATASET_NAMES[setting["dataset"]], "learner": setting["learner"]}
    menus = {law: certified_menus(setting, banks[f"{law}_calibration"]) for law in ("Q0", *LAWS)}
    risks, shifts = [], []
    for calibration, evaluation in (("Q0", "Q0"), *((c, law) for law in LAWS for c in ("Q0", law))):
        bank = banks[f"{evaluation}_evaluation"]
        for method in METHODS:
            issued = [menu[method] for menu in menus[calibration] if len(menu[method])]
            risk, low, high = mean_risk([(bank[:, columns] <= 0.5).any(axis=1) for columns in issued])
            risks.append({**label, "calibration_law": calibration, "evaluation_law": evaluation, "method": method,
                          "queries": len(setting["queries"]), "issued": len(issued),
                          "joint_risk": risk, "low": low, "high": high})
    groups = {"all candidates": [c["column"] for q in setting["queries"]
                                 for c in q["pools"]["ARCHIVED_POOL"][:POOL_SIZE]],
              "options of the DIRECT menus": np.concatenate([menu["DIRECT"] for menu in menus["Q0"]])}
    for law in LAWS:
        shift = banks[f"{law}_evaluation"].mean(axis=0) - banks["Q0_evaluation"].mean(axis=0)
        for name, columns in groups.items():
            shifts.append({**label, "evaluation_law": law, "candidates": name, "count": len(columns),
                           "mean_margin_shift": shift[columns].mean(),
                           "share_shifted_down": (shift[columns] < 0).mean()})
    return risks, shifts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", type=int, choices=list(AGE), default=list(AGE))
    parser.add_argument("--learners", nargs="+", choices=LEARNERS, default=list(LEARNERS))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    risks, shifts = [], []
    for identity in [(d, 1, learner) for d in args.datasets for learner in args.learners]:
        setting = load_setting(*identity)
        new_risks, new_shifts = analyse(setting, fit_banks(setting, args.threads))
        risks += new_risks
        shifts += new_shifts
        print(setting_name(*identity), "done", flush=True)
    folder = OUTPUTS / "retraining_laws"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(risks).to_csv(folder / "joint_risk.csv", index=False)
    pd.DataFrame(shifts).to_csv(folder / "margin_shift.csv", index=False)
