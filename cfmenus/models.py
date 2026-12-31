"""Model selection, estimators and the retraining laws."""
from __future__ import annotations

from fractions import Fraction
from itertools import product
from math import floor

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .features import Preprocessor
from .utils import CONFIG, keyed_seed, make_key, rng_from_key, seed_from_key, seed_label


def parameter_grid(learner):
    spec = CONFIG["learners"][learner]
    order = spec["grid_order"]
    return [dict(zip(order, values)) for values in product(*(spec["grid"][name] for name in order))]


def make_estimator(learner, params, seed, threads=2):
    options = {**CONFIG["learners"][learner]["fixed"], **params, "random_state": int(seed)}
    if learner == "RF":
        return RandomForestClassifier(**options, n_jobs=threads)
    return HistGradientBoostingClassifier(**options)


def fit(estimator, X, y, threads=2):
    with threadpool_limits(limits=threads):
        return estimator.fit(X, y)


def score_positive(estimator, X):
    """Probability of the favourable class."""
    if len(X) == 0:
        return np.zeros(0)
    with joblib.parallel_backend("sequential"), threadpool_limits(limits=1):
        probability = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    return probability[:, list(estimator.classes_).index(1)]


def select_parameters(training, features, spec, dataset, split, learner, threads=2):
    """Grid configuration with the largest AUROC on the tuning fold; the first maximum wins."""
    development = training[training.partition == "development"]
    tuning = training[training.partition == "tuning"]
    preprocessor = Preprocessor(spec).fit(development[features])
    X_fit, X_tune = preprocessor.transform(development[features]), preprocessor.transform(tuning[features])
    y_fit, y_tune = development.y.to_numpy(dtype=int), tuning.y.to_numpy(dtype=int)
    grid, scores = parameter_grid(learner), []
    for number, params in enumerate(grid, start=1):
        seed = seed_from_key(make_key(dataset, split, learner, "Q0", "TUNING", number, None, "estimator"))
        model = fit(make_estimator(learner, params, seed, threads), X_fit, y_fit, threads)
        scores.append(roc_auc_score(y_tune, score_positive(model, X_tune)))
    return grid[int(np.argmax(scores))], scores


def class_bootstrap(y, rng):
    """Class-stratified bootstrap rows: class 0 first, then class 1."""
    return np.concatenate([rng.choice(rows, size=len(rows), replace=True)
                           for rows in (np.flatnonzero(y == 0), np.flatnonzero(y == 1))])


def original_model(X, y, params, dataset, split, learner, threads=2):
    seed = seed_from_key(make_key(dataset, split, learner, "Q0", "ORIGINAL", 1, None, "estimator"))
    return fit(make_estimator(learner, params, seed, threads), X, y, threads)


def first_stage_model(X, y, params, dataset, split, learner, role, replica, threads=2):
    """Retrained model of the first stage: role PROPOSAL (1-20) or PRIMARY_CALIBRATION (1-99)."""
    def key(stream):
        return make_key(dataset, split, learner, "Q0", role, replica, None, stream)

    rows = class_bootstrap(y, rng_from_key(key("row_sampling")))
    return fit(make_estimator(learner, params, seed_from_key(key("estimator")), threads), X[rows], y[rows], threads)


def fresh_model(X, y, params, dataset, split, learner, role, replica, threads=2):
    """Retrained model of the main evaluation: role FRESH_CALIBRATION or FRESH_EVALUATION."""
    cfg = CONFIG["evaluation"]
    items = [cfg["master_seed"], seed_label("evaluation"), dataset, split, learner, role, replica]
    rows = class_bootstrap(y, np.random.default_rng(keyed_seed(*items, "row_sampling")))
    return fit(make_estimator(learner, params, keyed_seed(*items, "estimator"), threads), X[rows], y[rows], threads)


def new_bank_model(X, y, params, dataset, split, learner, bank, replica, threads=2):
    """Retrained model of one of the ten additional calibration banks."""
    items = [CONFIG["evaluation"]["master_seed"], seed_label("new_banks"), dataset, split, learner,
             f"A_BANK_{bank:02d}", replica]
    rows = class_bootstrap(y, np.random.default_rng(keyed_seed(*items, "row_sampling", size=16)))
    return fit(make_estimator(learner, params, keyed_seed(*items, "estimator"), threads), X[rows], y[rows], threads)


def law_design(y, age, params, learner, law):
    """Class quotas, within-class sampling probabilities and parameters of a retraining law.

    Q0 is the class-stratified bootstrap. Q1 lowers the favourable share by ten points,
    Q2 doubles the weight of rows at or above the median age, and Q3 doubles the minimum leaf size.
    """
    n, positive = len(y), int(y.sum())
    quota = {0: n - positive, 1: positive}
    weights = {0: None, 1: None}
    params = dict(params)
    if law == "Q1":
        target = min(Fraction(19, 20), max(Fraction(1, 20), Fraction(positive, n) - Fraction(1, 10)))
        quota[1] = floor(n * target + Fraction(1, 2))
        quota[0] = n - quota[1]
    elif law == "Q2":
        raw = np.where(age >= np.median(age), 2.0, 1.0)
        weights = {label: raw[y == label] / raw[y == label].sum() for label in (0, 1)}
    elif law == "Q3":
        params["min_samples_leaf"] = 2 * params.get(
            "min_samples_leaf", CONFIG["learners"][learner]["fixed"].get("min_samples_leaf"))
    elif law != "Q0":
        raise ValueError(f"Unknown law: {law}")
    return quota, weights, params


def law_model(X, y, age, params, dataset, learner, law, role, replica, threads=2):
    """Retrained model under law Q0-Q3 on the first split."""
    def key(stream):
        return make_key(dataset, 1, learner, law, role, replica, None, stream)

    quota, weights, params = law_design(y, age, params, learner, law)
    rng = rng_from_key(key("row_sampling"))
    rows = np.concatenate([rng.choice(np.flatnonzero(y == label), size=quota[label], replace=True, p=weights[label])
                           for label in (0, 1)])
    options = {**CONFIG["learners"][learner]["fixed"], **params}
    estimator = make_estimator(learner, options, seed_from_key(key("estimator")), threads)
    return fit(estimator, X[rows], y[rows], threads)
