"""Step 2: certify menus with 199 calibration models and evaluate them on 600 further models."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.evaluation import (compare_operating_points, decide_all, evaluate, other_risk_targets,
                                two_bank_agreement)
from cfmenus.models import fresh_model, score_positive
from cfmenus.setting import load_setting
from cfmenus.utils import CONFIG, parse_settings, setting_name, write_json


def fit_bank(setting, role, size, threads):
    """Predictions of all candidate profiles and held-out diagnostics of each retrained model."""
    path = setting["folder"] / f"{role.lower()}.npz"
    if path.exists():
        return np.load(path)["probability"]
    rows, diagnostics = [], []
    for b in range(1, size + 1):
        model = fresh_model(setting["X_train"], setting["y_train"], setting["parameters"], setting["dataset"],
                            setting["split"], setting["learner"], role, b, threads)
        rows.append(score_positive(model, setting["X_candidates"]))
        heldout = score_positive(model, setting["X_heldout"])
        diagnostics.append({"role": role, "model": b, "favorable_rate": float(np.mean(heldout > 0.5)),
                            "accuracy": accuracy_score(setting["y_heldout"], heldout > 0.5),
                            "auroc": roc_auc_score(setting["y_heldout"], heldout)})
    np.savez_compressed(path, probability=np.vstack(rows))
    pd.DataFrame(diagnostics).to_csv(setting["folder"] / f"{role.lower()}_diagnostics.csv", index=False)
    return np.vstack(rows)


def run(identity, threads):
    setting, cfg = load_setting(*identity), CONFIG["evaluation"]
    calibration = fit_bank(setting, "FRESH_CALIBRATION", cfg["calibration_models"], threads)
    decisions = decide_all(setting["queries"], calibration)
    write_json(setting["folder"] / "decisions.json", decisions)
    evaluation = fit_bank(setting, "FRESH_EVALUATION", cfg["evaluation_models"], threads)
    tables = evaluate(setting, decisions, evaluation)
    tables["operating_point_changes"] = compare_operating_points(setting, decisions, evaluation)
    tables["risk_targets"] = other_risk_targets(setting, calibration, evaluation)
    tables["two_bank_agreement"] = two_bank_agreement(setting, calibration)
    for name, table in tables.items():
        table.to_csv(setting["folder"] / f"{name}.csv", index=False)
    primary = tables["paired_direct_rsc"].query("policy == 'ARCHIVED_POOL' and cap == 20 and calibration_B == 99")
    print(setting_name(*identity), "issued:", int(primary.issued.sum()), "of", len(primary),
          "cheaper with DIRECT:", int((primary.cost_saving > 1e-12).sum()), flush=True)


if __name__ == "__main__":
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    for identity in args.settings:
        run(identity, args.threads)
