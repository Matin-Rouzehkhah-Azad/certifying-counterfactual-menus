"""Read the UCI source files and assign grouped five-fold partitions."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


class DataValidationError(ValueError):
    """The source or specification disagrees with the expected data format."""


class _RowParseError(ValueError):
    """A single source record cannot be represented without inventing values."""


ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
GERMAN_COLUMNS = [
    "laufkont", "laufzeit", "moral", "verw", "hoehe", "sparkont", "beszeit", "rate",
    "famges", "buerge", "wohnzeit", "verm", "alter", "weitkred", "wohn", "bishkred",
    "beruf", "pers", "telef", "gastarb", "kredit",
]
DEFAULT_COLUMNS = ["ID", *[f"X{i}" for i in range(1, 24)], "Y"]
METADATA_COLUMNS = [
    "row_id", "source_file", "source_line", "source_id", "raw_target", "y", "group_id",
]
ADULT_EDUCATION = dict(enumerate([
    "Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th",
    "HS-grad", "Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors", "Masters",
    "Prof-school", "Doctorate",
], start=1))

# Transcribed from the UCI adult.names, codetable.txt, and official
# Default metadata. These describe source support, not learned encoder support.
ADULT_CATEGORIES = {
    "workclass": ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov",
                  "Local-gov", "State-gov", "Without-pay", "Never-worked"],
    "marital-status": ["Married-civ-spouse", "Divorced", "Never-married", "Separated",
                       "Widowed", "Married-spouse-absent", "Married-AF-spouse"],
    "occupation": ["Tech-support", "Craft-repair", "Other-service", "Sales",
                   "Exec-managerial", "Prof-specialty", "Handlers-cleaners",
                   "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
                   "Transport-moving", "Priv-house-serv", "Protective-serv", "Armed-Forces"],
    "relationship": ["Wife", "Own-child", "Husband", "Not-in-family", "Other-relative",
                     "Unmarried"],
    "race": ["White", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other", "Black"],
    "sex": ["Female", "Male"],
    "native-country": ["United-States", "Cambodia", "England", "Puerto-Rico", "Canada",
                       "Germany", "Outlying-US(Guam-USVI-etc)", "India", "Japan", "Greece",
                       "South", "China", "Cuba", "Iran", "Honduras", "Philippines",
                       "Italy", "Poland", "Jamaica", "Vietnam", "Mexico", "Portugal",
                       "Ireland", "France", "Dominican-Republic", "Laos", "Ecuador",
                       "Taiwan", "Haiti", "Columbia", "Hungary", "Guatemala", "Nicaragua",
                       "Scotland", "Thailand", "Yugoslavia", "El-Salvador",
                       "Trinadad&Tobago", "Peru", "Hong", "Holand-Netherlands"],
    "education-num": list(range(1, 17)),
}
GERMAN_CATEGORIES = {
    "laufkont": [1, 2, 3, 4], "moral": list(range(5)), "verw": list(range(11)),
    "sparkont": [1, 2, 3, 4, 5], "beszeit": [1, 2, 3, 4, 5], "rate": [1, 2, 3, 4],
    "famges": [1, 2, 3, 4], "buerge": [1, 2, 3], "wohnzeit": [1, 2, 3, 4],
    "verm": [1, 2, 3, 4], "weitkred": [1, 2, 3], "wohn": [1, 2, 3],
    "bishkred": [1, 2, 3, 4], "beruf": [1, 2, 3, 4], "pers": [1, 2],
    "telef": [1, 2], "gastarb": [1, 2],
}
DEFAULT_CATEGORIES = {
    "X2": [1, 2], "X3": [1, 2, 3, 4], "X4": [1, 2, 3],
    **{f"X{i}": [-1, *range(1, 10)] for i in range(6, 12)},
}


def _schema(dataset_spec: dict) -> dict:
    dataset_id = dataset_spec.get("id")
    if dataset_id == 2:
        columns, target, excludes = ADULT_COLUMNS, "income", {"fnlwgt", "education"}
        categories, files = ADULT_CATEGORIES, ["adult.data", "adult.test"]
        integer_columns = {"age", "fnlwgt", "education-num", "capital-gain",
                           "capital-loss", "hours-per-week"}
        units = {"age": "years", "education-num": "ordered education rank (1-16)",
                 "capital-gain": "recorded capital amount; currency/period not specified by source",
                 "capital-loss": "recorded capital amount; currency/period not specified by source",
                 "hours-per-week": "hours/week"}
        mapping = {"<=50K": 0, ">50K": 1}
        category_source = "UCI Adult adult.names; education-num/education correspondence"
    elif dataset_id == 573:
        columns, target, excludes = GERMAN_COLUMNS, "kredit", set()
        categories, files = GERMAN_CATEGORIES, ["SouthGermanCredit.asc"]
        integer_columns = set(columns)
        units = {"laufzeit": "months", "hoehe": "unknown monotone transformed amount; not DM",
                 "alter": "years", "sparkont": "savings-band code; 1 unknown/no savings account",
                 "rate": "installment-burden band code (reverse burden order)",
                 "wohnzeit": "residence-duration band code", "bishkred": "credit-count band code"}
        mapping = {"0": 0, "1": 1}
        category_source = "UCI South German Credit codetable.txt and read_SouthGermanCredit.R"
    elif dataset_id == 350:
        columns, target, excludes = DEFAULT_COLUMNS, "Y", {"ID"}
        categories, files = DEFAULT_CATEGORIES, ["default_uci_data.csv"]
        integer_columns = set(columns)
        units = {"X1": "NTD", "X5": "years", **{f"X{i}": "NTD" for i in range(12, 24)}}
        mapping = {"0": 1, "1": 0}
        category_source = "UCI Default of Credit Card Clients default_uci_metadata.json"
    else:
        raise DataValidationError(f"Unsupported dataset id: {dataset_id!r}")
    if set(dataset_spec.get("exclude", [])) != excludes:
        raise DataValidationError(f"Dataset {dataset_id}: exclusions disagree with fixed source schema")
    feature_order = [c for c in columns if c != target and c not in excludes]
    types: dict[str, str] = {}
    for key, kind in [("numerical", "numeric"), ("ordered", "ordered"), ("nominal", "nominal")]:
        for field in dataset_spec.get(key, []):
            if field in types:
                raise DataValidationError(f"Feature appears in multiple type lists: {field}")
            types[field] = kind
    if set(types) != set(feature_order):
        raise DataValidationError("Feature type lists do not exactly cover retained source predictors")
    if any(types[c] == "numeric" for c in categories):
        raise DataValidationError("Documented categorical fields cannot be silently treated as numeric")
    return {
        "dataset_id": dataset_id, "dataset_name": dataset_spec.get("name", str(dataset_id)),
        "source_columns": list(columns), "source_data_files": files,
        "source_target": target, "target_mapping": mapping,
        "feature_order": feature_order, "types": types,
        "numerical": [c for c in feature_order if types[c] == "numeric"],
        "ordered": [c for c in feature_order if types[c] == "ordered"],
        "nominal": [c for c in feature_order if types[c] == "nominal"],
        "storage_types": {c: "integer" if c in integer_columns else "string" for c in feature_order},
        "aliases": {c: dataset_spec.get("aliases", {}).get(c, c) for c in feature_order},
        "units": {c: units.get(c, "category code" if c in integer_columns else "category label")
                  for c in feature_order},
        "documented_categories": {c: sorted(categories[c]) for c in feature_order if c in categories},
        "category_source": category_source,
        "unknown_categories": {}, "missing_raw_tokens": ["", "?"],
        "source_period": dataset_spec.get("source_period"),
        "monthly_order": list(dataset_spec.get("monthly_order", [])),
        "group_serialization": "SHA256(JSON(raw retained feature vector in source order, ensure_ascii=True, separators=(',', ':')))",
        "integer_source_columns": sorted(integer_columns),
    }


def feature_names(dataset_spec: dict) -> list:
    """Names of the predictors in the order used throughout the experiments."""
    return list(_schema(dataset_spec)["feature_order"])


def _integer(value: str, field: str) -> int | None:
    cleaned = value.strip()
    if cleaned in {"", "?"}:
        return None
    if not re.fullmatch(r"[+-]?\d+", cleaned):
        raise _RowParseError(f"non_integer:{field}:{cleaned!r}")
    parsed = int(cleaned)
    if not -(2**63) <= parsed < 2**63:
        raise _RowParseError(f"integer_out_of_Int64_range:{field}")
    return parsed


def _source_records(path: Path, schema: dict) -> Iterator[tuple[int, list[str]]]:
    """Yield physical, one-line source records; preserve source line numbering."""
    is_german = schema["dataset_id"] == 573
    has_header = schema["dataset_id"] != 2
    header_seen = not has_header
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            if schema["dataset_id"] == 2 and line.lstrip().startswith("|"):
                continue
            try:
                values = line.split() if is_german else next(csv.reader([line], strict=True))
            except csv.Error as exc:
                raise DataValidationError(f"Invalid CSV syntax at {path.name}:{line_number}: {exc}") from exc
            if not header_seen:
                observed = [v.strip() for v in values]
                if observed != schema["source_columns"]:
                    raise DataValidationError(f"Unexpected header in {path.name}: {observed!r}")
                header_seen = True
                continue
            yield line_number, values
    if not header_seen:
        raise DataValidationError(f"Missing header in {path.name}")


def canonicalize_dataset(raw_dir: Path, dataset_spec: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Read one benchmark, retaining raw integers and multiplicity.

    Expected counts refer to nonblank source records and their valid favorable
    outcomes, before exclusions. Source and retained counts are both reported.
    Missing outcomes and irrecoverable row values are individually excluded;
    unknown labels, schema changes, and inconsistent Adult education fail loudly.
    """
    raw_dir = Path(raw_dir)
    schema = _schema(dataset_spec)
    source_columns = schema["source_columns"]
    target = schema["source_target"]
    feature_order = schema["feature_order"]
    rows: list[dict[str, Any]] = []
    exclusions: list[dict] = []
    source_count = favorable_count = 0
    per_file: dict[str, int] = {}
    for filename in schema["source_data_files"]:
        path = raw_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Source file is missing (see README.md): {path}")
        per_file[filename] = 0
        for line_number, values in _source_records(path, schema):
            source_count += 1
            per_file[filename] += 1
            identity = {"row_id": f"{filename}:{line_number}", "source_file": filename,
                        "source_line": line_number}
            if len(values) != len(source_columns):
                exclusions.append({**identity, "reason": f"field_count:{len(values)};expected:{len(source_columns)}"})
                continue
            raw = dict(zip(source_columns, values))
            raw_label = raw[target]
            normalized_label = raw_label.strip()
            if schema["dataset_id"] == 2:
                normalized_label = normalized_label.removesuffix(".")
            if normalized_label in {"", "?"}:
                exclusions.append({**identity, "reason": "missing_outcome"})
                continue
            if normalized_label not in schema["target_mapping"]:
                raise DataValidationError(f"Unknown target {raw_label!r} at {identity['row_id']}")
            y = schema["target_mapping"][normalized_label]
            favorable_count += y
            try:
                parsed = {
                    field: (_integer(value, field) if field in schema["integer_source_columns"]
                            else (value.strip() if value.strip() not in {"", "?"} else None))
                    for field, value in raw.items() if field != target
                }
            except _RowParseError as exc:
                exclusions.append({**identity, "reason": str(exc)})
                continue
            if schema["dataset_id"] == 2:
                code, label = parsed["education-num"], parsed["education"]
                if code is not None and code not in ADULT_EDUCATION:
                    raise DataValidationError(f"Invalid education-num at {identity['row_id']}: {code}")
                if label is not None and label not in ADULT_EDUCATION.values():
                    raise DataValidationError(f"Unknown education label at {identity['row_id']}: {label!r}")
                if code is not None and label is not None and ADULT_EDUCATION[code] != label:
                    raise DataValidationError(f"Inconsistent education pair at {identity['row_id']}: {label!r}, {code}")
            vector = [parsed[field] for field in feature_order]
            serialized = json.dumps(vector, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            group_id = hashlib.sha256(serialized.encode("ascii")).hexdigest()
            stored_raw_target = raw_label if schema["dataset_id"] == 2 else int(normalized_label)
            rows.append({**identity, "source_id": parsed.get("ID"), "raw_target": stored_raw_target,
                         "y": y, "group_id": group_id,
                         **{field: parsed[field] for field in feature_order}})
    for key, observed in [("expected_rows", source_count), ("expected_favorable", favorable_count)]:
        expected = dataset_spec.get(key)
        if expected is not None and int(expected) != observed:
            raise DataValidationError(f"{schema['dataset_name']} {key}: expected {expected}, observed {observed}")
    frame = pd.DataFrame(rows, columns=[*METADATA_COLUMNS, *feature_order])
    integer_fields = ["source_line", "source_id", "y", *[
        c for c in feature_order if schema["storage_types"][c] == "integer"]]
    if schema["dataset_id"] != 2:
        integer_fields.append("raw_target")
    for field in integer_fields:
        frame[field] = pd.array(frame[field], dtype="Int64")
    # Explicit object columns retain Python None and do not depend on pandas'
    # version-specific inferred string dtype or missing representation.
    for field in ["row_id", "source_file", "group_id", *(
        ["raw_target"] if schema["dataset_id"] == 2 else []), *[
        c for c in feature_order if schema["storage_types"][c] == "string"]]:
        frame[field] = pd.Series([row[field] for row in rows], dtype=object, index=frame.index)
    unknown_counts: dict[str, dict[str, int]] = {}
    for field, support in schema["documented_categories"].items():
        counts = Counter(row[field] for row in rows if row[field] is not None and row[field] not in support)
        schema["unknown_categories"][field] = sorted(counts)
        if counts:
            unknown_counts[field] = {str(value): int(counts[value]) for value in sorted(counts)}
    group_sizes = frame.groupby("group_id", sort=True).size()
    conflicts = []
    for group_id in frame.groupby("group_id", sort=True)["y"].nunique().loc[lambda s: s > 1].index:
        members = frame.loc[frame["group_id"] == group_id]
        conflicts.append({"group_id": group_id, "rows": len(members),
                          "label_counts": {str(k): int(v) for k, v in members["y"].value_counts().items()},
                          "row_ids": members["row_id"].tolist()})
    report = {
        "dataset_id": schema["dataset_id"], "dataset_name": schema["dataset_name"],
        "source_records": source_count, "source_favorable_count": favorable_count,
        "source_records_by_file": per_file, "retained_rows": len(frame),
        "retained_favorable_count": int(frame["y"].sum()),
        "excluded_rows": len(exclusions), "exclusions": exclusions,
        "missing_predictors": {c: int(frame[c].isna().sum()) for c in feature_order},
        "undocumented_category_counts": unknown_counts,
        "unique_groups": len(group_sizes), "duplicate_group_count": int((group_sizes > 1).sum()),
        "duplicate_excess_rows": int((group_sizes - 1).clip(lower=0).sum()),
        "conflicting_label_group_count": len(conflicts), "conflicting_label_groups": conflicts,
        "duplicate_source_id_rows": int(frame.loc[frame["source_id"].notna(), "source_id"].duplicated().sum()),
        "multiplicity_preserved": True,
        "hash_inputs": "retained raw predictors only, in source column order",
        "expected_counts_scope": "source records and valid source outcomes before row exclusions",
    }
    return frame, report, schema


def make_splits(frame: pd.DataFrame, dataset_spec: dict, repetition: int,
                split_seed: int) -> tuple[pd.DataFrame, dict]:
    """Assign one fixed five-fold grouped split without seed searching or retries."""
    required = {"row_id", "group_id", "y"}
    if not required.issubset(frame.columns):
        raise DataValidationError(f"Missing split columns: {sorted(required - set(frame.columns))}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise DataValidationError("Split input is empty or has missing IDs/labels")
    if frame["row_id"].duplicated().any():
        raise DataValidationError("row_id must identify each retained physical source row uniquely")
    if set(frame["y"].unique()) != {0, 1}:
        raise DataValidationError("Split input must contain both binary labels 0 and 1")
    if frame["group_id"].nunique() < 5:
        raise DataValidationError("Five-fold grouped splitting requires at least five groups")
    if isinstance(repetition, bool) or not isinstance(repetition, (int, np.integer)) or repetition < 1:
        raise DataValidationError("Outer repetition must be a positive one-based integer")
    if isinstance(split_seed, bool) or not isinstance(split_seed, (int, np.integer)) or not 0 <= split_seed < 2**32:
        raise DataValidationError("split_seed must be a uint32-compatible integer")
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=int(split_seed))
    fold = np.full(len(frame), -1, dtype=np.int64)
    y = frame["y"].to_numpy(dtype=np.int64)
    groups = frame["group_id"].to_numpy(dtype=object)
    try:
        for number, (_, held_indices) in enumerate(splitter.split(np.zeros((len(frame), 1)), y, groups)):
            if np.any(fold[held_indices] != -1):
                raise DataValidationError("Overlapping held-out folds")
            fold[held_indices] = number
    except ValueError as exc:
        raise DataValidationError(f"Grouped split failed for the fixed seed {split_seed}: {exc}") from exc
    if np.any(fold < 0) or set(fold) != set(range(5)):
        raise DataValidationError("Every row and every declared fold must be assigned")
    out = frame[["row_id", "group_id", "y"]].reset_index(drop=True).copy()
    out["y"] = pd.array(out["y"], dtype="Int64")
    out["fold"] = pd.array(fold, dtype="Int64")
    out["partition"] = pd.Series(["query" if f == 0 else "tuning" if f == 1 else "development"
                                  for f in fold], dtype=object)
    out["is_retraining"] = fold != 0
    if (out.groupby("group_id", sort=False)["fold"].nunique() != 1).any():
        raise DataValidationError("Identical raw feature groups leak across folds")
    partitions = {}
    for partition in ["query", "tuning", "development"]:
        part = out.loc[out["partition"] == partition]
        if set(part["y"].unique()) != {0, 1}:
            raise DataValidationError(f"Partition {partition} does not contain both classes; fixed seed is not replaced")
        partitions[partition] = {"rows": len(part), "groups": int(part["group_id"].nunique()),
                                 "class_counts": {str(k): int(v) for k, v in part["y"].value_counts().items()}}
    report = {
        "dataset_id": dataset_spec.get("id"), "repetition": int(repetition),
        "split_seed": int(split_seed), "method": "StratifiedGroupKFold",
        "n_splits": 5, "shuffle": True, "partitions": partitions,
        "fold_row_counts": {str(k): int(v) for k, v in out["fold"].value_counts().sort_index().items()},
        "retraining_rows": int(out["is_retraining"].sum()),
        "group_leakage": False, "both_classes_in_each_partition": True,
        "seed_retries": 0,
    }
    return out, report
