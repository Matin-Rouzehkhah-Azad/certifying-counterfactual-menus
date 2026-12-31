"""One experimental setting: a dataset, an outer split and a learner."""
from __future__ import annotations

from copy import deepcopy

import joblib
import numpy as np
import pandas as pd

from .data import canonicalize_dataset, make_splits
from .features import ActionSpace, Preprocessor
from .models import first_stage_model, original_model, score_positive, select_parameters
from .search import encode, first_stage_pool, index_profiles, policy_pool, select_queries
from .utils import CONFIG, DATASETS, ROOT, make_key, read_json, seed_from_key, setting_name, write_json

RAW = ROOT / "data" / "raw"
OUTPUTS = ROOT / "outputs"
AGE = {2: "age", 573: "alter"}


def load_split(dataset, split):
    """Cleaned data with the partition of one outer split, and the feature description."""
    frame, _, schema = canonicalize_dataset(RAW, DATASETS[dataset])
    spec = deepcopy(DATASETS[dataset])
    for name in ("feature_order", "documented_categories", "unknown_categories", "storage_types", "units", "aliases"):
        if name in schema:
            spec[name] = deepcopy(schema[name])
    seed = seed_from_key(make_key(dataset, split, None, "NONE", "SPLIT", None, None, "partition"))
    folds, _ = make_splits(frame, DATASETS[dataset], split, seed)
    return pd.concat([frame, folds[["fold", "partition", "is_retraining"]]], axis=1), spec


def build_setting(dataset, split, learner):
    """Training data, encoder and action space; the held-out fold provides the queries."""
    frame, spec = load_split(dataset, split)
    features = list(spec["feature_order"])
    training, heldout = frame[frame.is_retraining], frame[~frame.is_retraining]
    preprocessor = Preprocessor(spec).fit(training[features])
    return {"dataset": dataset, "split": split, "learner": learner, "spec": spec, "features": features,
            "training": training, "heldout": heldout, "preprocessor": preprocessor,
            "actions": ActionSpace(spec).fit(training[features]),
            "X_train": preprocessor.transform(training[features]), "y_train": training.y.to_numpy(dtype=np.int64),
            "X_heldout": preprocessor.transform(heldout[features]), "y_heldout": heldout.y.to_numpy(dtype=np.int64),
            "folder": OUTPUTS / setting_name(dataset, split, learner)}


def prepare(dataset, split, learner, threads=2):
    """Select parameters, fit the original and proposal models, and build all candidate pools."""
    setting = build_setting(dataset, split, learner)
    params, tuning = select_parameters(setting["training"], setting["features"], setting["spec"],
                                       dataset, split, learner, threads)
    X, y, identity = setting["X_train"], setting["y_train"], (dataset, split, learner)
    original = original_model(X, y, params, *identity, threads=threads)
    proposals = [first_stage_model(X, y, params, *identity, "PROPOSAL", b, threads)
                 for b in range(1, CONFIG["first_stage"]["proposal_models"] + 1)]
    queries = select_queries(setting, original)
    for query in queries:
        query["pools"] = {"ARCHIVED_POOL": first_stage_pool(setting, query, original, proposals)}
        for policy in ("REGENERATED_POLICY", "CONSTRAINED_PROFILE"):
            query["pools"][policy] = policy_pool(setting, query, policy, original, proposals)
    index_profiles(queries)
    setting["folder"].mkdir(parents=True, exist_ok=True)
    joblib.dump({"original": original, "proposals": proposals}, setting["folder"] / "models.joblib", compress=3)
    write_json(setting["folder"] / "queries.json", {"parameters": params, "tuning_auroc": tuning, "queries": queries})
    return queries


def load_setting(dataset, split, learner, models=False):
    """Prepared setting with its parameters, queries and encoded candidate profiles."""
    setting = build_setting(dataset, split, learner)
    saved = read_json(setting["folder"] / "queries.json")
    setting.update(parameters=saved["parameters"], queries=saved["queries"])
    setting["profiles"] = index_profiles(setting["queries"])
    setting["X_candidates"] = encode(setting, setting["profiles"])
    if models:
        setting.update(joblib.load(setting["folder"] / "models.joblib"))
    return setting


def prediction_bank(setting, build, replicas, X=None):
    """Matrix of favourable-class probabilities: one row per retrained model, one column per profile."""
    X = setting["X_candidates"] if X is None else X
    return np.vstack([score_positive(build(b), X) for b in replicas])
