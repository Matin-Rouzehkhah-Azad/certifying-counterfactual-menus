"""Retraining of the complete pipeline: resampling, encoding, model selection and final fit.

Every draw gives two models trained on the same resampled rows with the same final seed:
QT repeats the encoding and the model selection, QP keeps the original encoding and parameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .features import Preprocessor
from .models import fit, make_estimator, parameter_grid, score_positive
from .statistics import bounded_mean_interval
from .utils import CONFIG, keyed_seed, seed_label

ROLES = {"C_RETUNED_CALIBRATION": CONFIG["full_pipeline"]["calibration_models"],
         "C_RETUNED_EVALUATION": CONFIG["full_pipeline"]["evaluation_models"]}


def resample(training, seed):
    """Class-stratified bootstrap within the development part and within the tuning part."""
    rng = np.random.default_rng(seed)
    part, y = training.partition.to_numpy(), training.y.to_numpy()
    rows = []
    for name in ("development", "tuning"):
        strata = [np.flatnonzero((part == name) & (y == label)) for label in (0, 1)]
        rows.append(np.concatenate([rng.choice(stratum, len(stratum), replace=True) for stratum in strata]))
    return rows


def retrain(setting, role, draw, threads=2):
    """One draw: predictions for the candidate profiles under QT and QP, and a record of the selection."""
    items = (CONFIG["evaluation"]["master_seed"], seed_label("full_pipeline"), setting["dataset"],
             setting["split"], setting["learner"], role, draw)
    training, features, spec = setting["training"], setting["features"], setting["spec"]
    grid, y = parameter_grid(setting["learner"]), setting["y_train"]
    final_seed = keyed_seed(*items, "estimator")
    development, tuning = resample(training, keyed_seed(*items, "row_sampling", size=16))
    rows = np.concatenate([development, tuning])

    def estimate(number, seed, X, target):
        return fit(make_estimator(setting["learner"], grid[number], seed, threads), X, target, threads)

    encoder = Preprocessor(spec).fit(training.iloc[development][features])
    X_fit = encoder.transform(training.iloc[development][features])
    X_tune = encoder.transform(training.iloc[tuning][features])
    scores = [roc_auc_score(y[tuning], score_positive(
        estimate(i, keyed_seed(*items, f"tuning_estimator_{i + 1}"), X_fit, y[development]), X_tune))
        for i in range(len(grid))]
    chosen, original = int(np.argmax(scores)), grid.index(setting["parameters"])

    encoder = Preprocessor(spec).fit(training.iloc[rows][features])
    refitted = [encoder.transform(frame[features]) for frame in
                (training.iloc[rows], pd.DataFrame(setting["profiles"], columns=features), setting["heldout"])]
    kept = [setting["X_train"][rows], setting["X_candidates"], setting["X_heldout"]]
    same = chosen == original and all(np.array_equal(a, b) for a, b in zip(refitted, kept))

    def predictions(number, X, candidates, heldout):
        model = estimate(number, final_seed, X, y[rows])
        return score_positive(model, candidates), roc_auc_score(setting["y_heldout"], score_positive(model, heldout))

    QT, auroc_QT = predictions(chosen, *refitted)
    QP, auroc_QP = (QT, auroc_QT) if same else predictions(original, *kept)
    dropped = sum(len(set(values) - set(encoder.categories_.get(name, [])))
                  for name, values in setting["preprocessor"].categories_.items())
    record = {"role": role, "draw": draw, "chosen": chosen + 1, "original": original + 1, "auroc_QT": auroc_QT,
              "auroc_QP": auroc_QP, "dropped_categories": dropped}
    return QT, QP, record


def paired_law_difference(first, second):
    """Mean difference of two draws x menus failure matrices, paired by draw.

    A paired t interval is used with at least 30 non-zero differences, otherwise the difference
    of two bounded-mean intervals for the positive and the negative part.
    """
    difference = first.mean(axis=1) - second.mean(axis=1)
    n, mean = len(difference), float(difference.mean())
    if np.count_nonzero(difference) >= 30:
        half = stats.t.ppf(0.975, n - 1) * difference.std(ddof=1) / np.sqrt(n)
        low, high, method = mean - half, mean + half, "paired_t"
    else:
        positive, negative = (bounded_mean_interval(float(np.maximum(x, 0).mean()), n, 0.975)
                              for x in (difference, -difference))
        low, high, method = positive[0] - negative[1], positive[1] - negative[0], "conservative"
    conclusion = "higher" if low > 0 else "lower" if high < 0 else "unresolved"
    return {"difference": mean, "difference_low": low, "difference_high": high, "interval": method,
            "conclusion": conclusion}
