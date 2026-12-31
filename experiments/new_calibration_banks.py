"""Certification repeated with ten new banks of 199 retrained models in every setting.

Each bank gives one decision for B=199 and two for B=99 (models 1-99 and 100-198). The banks also
certify menus from the pools of the graded action limits. Requires steps 1 and 2 and action_limits.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.banks import issuance_probability, mean_jaccard, prediction_interval, spread
from cfmenus.evaluation import POINT_NAMES, TOLERANCE, decide_cell
from cfmenus.limits import FEATURES, LEVELS
from cfmenus.models import new_bank_model, score_positive
from cfmenus.rules import tolerance_rank
from cfmenus.search import encode, index_profiles
from cfmenus.setting import OUTPUTS, load_setting
from cfmenus.utils import CONFIG, DATASET_NAMES, keyed_seed, parse_settings, read_json, seed_label, setting_name

CFG = CONFIG["new_banks"]
BANKS, MODELS = CFG["banks"], CFG["models"]
LIMIT_POINTS = {(level, 50, 199): level for level in LEVELS}
METRICS = ("issued", "larger", "cheaper")


def load_with_limits(identity):
    """Setting whose queries also hold the L1-L3 pools; candidate columns cover all pools."""
    setting = load_setting(*identity)
    if identity[0] in FEATURES:
        for query, row in zip(setting["queries"], read_json(setting["folder"] / "limited_pools.json")):
            query["pools"].update(row["pools"])
            query["counts"] = row["counts"]
        setting["X_candidates"] = encode(setting, index_profiles(setting["queries"]))
    return setting


def fit_bank(setting, bank, threads):
    """Predictions of the 199 models of one new bank for all candidate profiles."""
    path = setting["folder"] / "new_banks" / f"bank_{bank:02d}.npz"
    if path.exists():
        return np.load(path)["probability"]
    identity = (setting["dataset"], setting["split"], setting["learner"])
    probability = np.vstack([
        score_positive(new_bank_model(setting["X_train"], setting["y_train"], setting["parameters"], *identity, bank, b,
                                      threads), setting["X_candidates"]) for b in range(1, MODELS + 1)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, probability=probability)
    return probability


def compare(query, point, bank, start):
    """DIRECT and RSC menus of one query: size, least cost and saving."""
    policy, cap, B = point
    pool, decision = query["pools"][policy][:cap], decide_cell(query, bank, policy, cap, B, start)
    menus = {rule: np.flatnonzero(decision[rule]["accepted"]) for rule in ("DIRECT", "RSC")}
    row = {"issued": len(menus["DIRECT"]) > 0, "larger": len(menus["DIRECT"]) > len(menus["RSC"]),
           "cheaper": False, "saving": np.nan, "relative_saving": np.nan}
    if row["issued"]:
        direct, rsc = (pool[decision[rule]["selected_index"]]["cost"] for rule in ("DIRECT", "RSC"))
        row.update(saving=rsc - direct, relative_saving=(rsc - direct) / rsc, cheaper=rsc - direct > TOLERANCE)
    return row, {rule: [pool[i] for i in menu] for rule, menu in menus.items()}, decision["DIRECT"]["selected_index"]


def option_changes(query, options):
    """Absolute change of every limited feature, except the loan amount, in original units."""
    return [{f: abs(float(o["profile"][f]) - float(query["factual"][f])) for f in query["limited_features"]}
            for o in options]


def analyse(setting, original_bank, banks, evaluation):
    """One row per query, operating point and bank, with the failure rate of both menus."""
    label = {"dataset": DATASET_NAMES[setting["dataset"]], "split": setting["split"], "learner": setting["learner"]}
    limited = setting["dataset"] in FEATURES
    points = {**POINT_NAMES, **(LIMIT_POINTS if limited else {})}
    failure, archived = np.stack(banks) <= 0.5, evaluation <= 0.5
    rows, changes = [], []
    for query in setting["queries"]:
        query["limited_features"] = [f for f in FEATURES.get(setting["dataset"], ()) if f != "hoehe"]
        for point, name in points.items():
            plan = [(b, start) for b in range(BANKS) for start in ((0, 99) if point[2] == 99 else (0,))]
            if point in POINT_NAMES:
                plan.insert(0, (None, 0))
            for b, start in plan:
                row, menus, selected = compare(query, point, original_bank if b is None else banks[b], start)
                bank = "original" if b is None else f"{b + 1:02d}" + ("" if point[2] == 199 else "ab"[start > 0])
                row = {**label, "query": query["query_id"], "point": name, "bank": bank,
                       "pool_size": len(query["pools"][point[0]][:point[1]]), **row}
                if row["issued"]:
                    for rule, menu in menus.items():
                        columns = [c["column"] for c in menu]
                        if point in POINT_NAMES:
                            row[f"{rule}_risk_600"] = 100 * archived[:, columns].any(axis=1).mean()
                        if b is not None:
                            others = [failure[i][:, columns].any(axis=1) for i in range(BANKS) if i != b]
                            if point in POINT_NAMES:
                                others.append(archived[:, columns].any(axis=1))
                            row[f"{rule}_risk_other_banks"] = 100 * np.concatenate(others).mean()
                    if point in LIMIT_POINTS:
                        pool = query["pools"][name]
                        for kind, options in (("all options", menus["DIRECT"]), ("cheapest option", [pool[selected]])):
                            medians = pd.DataFrame(option_changes(query, options)).median()
                            changes += [{**label, "point": name, "options": kind, "feature": f, "median_change": v}
                                        for f, v in medians.items()]
                rows.append(row)
    return rows, changes


def issuance_reference(setting, banks, evaluation):
    """Observed mean issuance minus its expectation given all 2,590 models, and the same
    difference after random re-partitions of the models into banks."""
    identity = (setting["dataset"], setting["split"], setting["learner"])
    pooled = np.concatenate([*banks, evaluation]) <= 0.5
    fresh, out = BANKS * MODELS, []
    rejects = {}
    for point, name in POINT_NAMES.items():
        columns = []
        for query in setting["queries"]:
            pool = query["pools"][point[0]][:point[1]]
            if pool:  # a menu is issued if and only if the highest-margin candidates pass jointly
                best = max(c["original_probability"] for c in pool)
                top = [c["column"] for c in pool if c["original_probability"] == best]
                columns.append(pooled[:, top].any(axis=1))
        rejects[point] = np.array(columns, dtype=np.uint8).reshape(-1, len(pooled)).T

    def difference(point, order):
        x, B = rejects[point][order], point[2]
        allowed, groups = B - tolerance_rank(B), x[:fresh].reshape(BANKS, MODELS, -1)
        halves = [groups[:, :99], groups[:, 99:198]] if B == 99 else [groups]
        observed = np.mean([(h.sum(axis=1, dtype=int) <= allowed).sum(axis=1).mean() for h in halves])
        total = x[fresh:].sum(axis=0, dtype=int)
        return observed, issuance_probability(B, len(pooled) - fresh)[total].sum()

    seeds = [keyed_seed(CONFIG["evaluation"]["master_seed"], seed_label("new_banks"), *identity, "A_REPARTITION", t,
                        "permutation", size=16) for t in range(1, CFG["repartitions"] + 1)]
    orders = [np.arange(len(pooled)), *(np.random.default_rng(seed).permutation(len(pooled)) for seed in seeds)]
    for t, order in enumerate(orders):
        for point, name in POINT_NAMES.items():
            observed, expected = difference(point, order)
            out.append({"dataset": DATASET_NAMES[identity[0]], "point": name, "repartition": t, "observed": observed,
                        "expected": expected})
    return pd.DataFrame(out)


def groups(frame):
    """Rows of every point, by dataset and together (if all three datasets are present)."""
    for point, part in frame.groupby("point", sort=False):
        names = list(part.dataset.unique())
        for dataset in names + (["All"] if len(names) == len(DATASET_NAMES) else []):
            yield point, dataset, part if dataset == "All" else part[part.dataset == dataset]


def summarize(frame):
    """Counts, overlap between banks, risks and savings."""
    frame = frame.assign(id=frame.dataset + "|" + frame.split.astype(str) + frame.learner + "|" + frame["query"],
                         setting=frame.dataset + "_" + frame.split.astype(str) + "_" + frame.learner)
    counts, savings, risk = [], [], []
    for point, dataset, part in groups(frame):
        new, original = part[part.bank != "original"], part[part.bank == "original"]
        label = {"point": point, "dataset": dataset}
        for metric in METRICS:
            values = new.groupby("bank")[metric].sum()
            sets = [set(g.id[g[metric]]) for _, g in new.groupby("bank")]
            low, high = prediction_interval(values)
            counts.append({**label, "metric": metric, "eligible": part.id.nunique(),
                           "nonempty_pools": part.id[part.pool_size > 0].nunique(),
                           "original": int(original[metric].sum()) if len(original) else None, **spread(values),
                           "pi_low": low, "pi_high": high, "banks_with_zero": int((values == 0).sum()),
                           "mean_jaccard": mean_jaccard(sets), "queries_in_any_bank": len(set.union(*sets)),
                           "queries_in_every_bank": len(set.intersection(*sets))})
        cheaper = new[new.cheaper]
        savings.append({**label, "cases": len(cheaper), "queries": cheaper.id.nunique(),
                        "saving_median": cheaper.saving.median(),
                        "relative_median": 100 * cheaper.relative_saving.median()})
    issued = frame[frame.issued & (frame.bank != "original")]
    for evaluation in ("risk_600", "risk_other_banks"):
        for (point, dataset, setting), part in issued.groupby(["point", "dataset", "setting"], sort=False):
            part = part[part[f"DIRECT_{evaluation}"].notna()]
            if len(part):
                by_bank = part.groupby("bank")[[f"DIRECT_{evaluation}", f"RSC_{evaluation}"]].mean()
                risk.append({"point": point, "dataset": dataset, "setting": setting, "evaluation": evaluation,
                             "menus": len(part), "DIRECT_mean": by_bank.iloc[:, 0].mean(),
                             "RSC_mean": by_bank.iloc[:, 1].mean(),
                             "DIRECT_menus_above_5": int((part[f"DIRECT_{evaluation}"] > 5 + 1e-9).sum()),
                             "RSC_menus_above_5": int((part[f"RSC_{evaluation}"] > 5 + 1e-9).sum())})
    return {"counts": pd.DataFrame(counts), "savings": pd.DataFrame(savings), "risk": pd.DataFrame(risk)}


def summarize_issuance(reference):
    """Position of the observed difference in its re-partition distribution."""
    total = reference.groupby(["point", "dataset", "repartition"], sort=False)[["observed", "expected"]].sum().reset_index()
    if total.dataset.nunique() == len(DATASET_NAMES):
        together = total.groupby(["point", "repartition"], sort=False)[["observed", "expected"]].sum().reset_index()
        total = pd.concat([total, together.assign(dataset="All")])
    rows = []
    for (point, dataset), part in total.groupby(["point", "dataset"], sort=False):
        part, actual = part[part.repartition > 0], part[part.repartition == 0].iloc[0]
        low, high = np.percentile(part.observed - part.expected, [2.5, 97.5])
        difference = actual.observed - actual.expected
        rows.append({"point": point, "dataset": dataset, "observed": actual.observed, "expected": actual.expected,
                     "reference_low": low, "reference_high": high,
                     "inside": bool(low - 1e-9 <= difference <= high + 1e-9)})
    return pd.DataFrame(rows)


def summarize_limits(settings, counts):
    """From candidate pools to served queries under every limit; C50/199 is the original search."""
    rows, table = [], counts.set_index(["dataset", "point", "metric"])
    for dataset in FEATURES:
        queries = [q for s in settings if s["dataset"] == dataset for q in s["queries"]]
        for name in ("C50/199", *LEVELS) if queries else ():
            pools = [q["pools"]["CONSTRAINED_PROFILE" if name == "C50/199" else name] for q in queries]
            full = [len(p) >= 50 if name == "C50/199" else q["counts"][name]["accepted"] > 50
                    for p, q in zip(pools, queries)]
            row = {"dataset": DATASET_NAMES[dataset], "limit": name, "eligible": len(queries),
                   "empty_pools": sum(not p for p in pools), "cap_binds": sum(full)}
            for metric in METRICS:
                line = table.loc[(DATASET_NAMES[dataset], name, metric)]
                row.update({f"{metric}_{k}": line[k] for k in ("mean", "min", "max")})
            rows.append(row)
    return pd.DataFrame(rows)


def run(identities, threads):
    rows, changes, references, settings = [], [], [], []
    for identity in identities:
        setting = load_with_limits(identity)
        banks = [fit_bank(setting, b, threads) for b in range(1, BANKS + 1)]
        original, evaluation = (np.load(setting["folder"] / f"{role}.npz")["probability"]
                                for role in ("fresh_calibration", "fresh_evaluation"))
        new_rows, new_changes = analyse(setting, original, banks, evaluation)
        rows += new_rows
        changes += new_changes
        width = evaluation.shape[1]
        references.append(issuance_reference(setting, [b[:, :width] for b in banks], evaluation))
        settings.append({k: setting[k] for k in ("dataset", "queries")})
        print(setting_name(*identity), "done", flush=True)
    frame = pd.DataFrame(rows)
    tables = summarize(frame)
    tables["issuance_check"] = summarize_issuance(pd.concat(references, ignore_index=True))
    tables["limits"] = summarize_limits(settings, tables["counts"])
    if changes:
        tables["option_sizes"] = pd.DataFrame(changes).groupby(["dataset", "point", "options", "feature"], sort=False)[
            "median_change"].agg(["size", "median"]).reset_index()
    return frame, tables


if __name__ == "__main__":
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    folder = OUTPUTS / "new_calibration_banks"
    folder.mkdir(parents=True, exist_ok=True)
    frame, tables = run(args.settings, args.threads)
    frame.to_csv(folder / "per_query.csv.gz", index=False)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
