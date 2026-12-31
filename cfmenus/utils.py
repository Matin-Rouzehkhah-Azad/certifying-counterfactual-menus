"""Reproducible random streams, JSON helpers and paths."""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "config" / "experiment.json").read_text(encoding="utf-8"))
DATASETS = {int(k): v for k, v in CONFIG["datasets"].items()}
DATASET_NAMES = {2: "Adult", 573: "SGC", 350: "Default"}
SPLITS = (1, 2, 3)
LEARNERS = ("RF", "HGB")
SETTINGS = [(d, r, l) for d in DATASET_NAMES for r in SPLITS for l in LEARNERS]


def jsonable(value):
    """Convert numpy and pandas values to plain JSON types; missing values become None."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported type: {type(value)}")


def stable_hash(value) -> str:
    """SHA-256 of the canonical JSON form; used to identify candidate profiles."""
    text = json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_key(dataset, split, learner, law, role, replica, query, stream):
    """Key of one random stream. Outer splits and tuning have their own master seed."""
    name = "split_and_tuning_seed" if role in ("SPLIT", "TUNING") else "master_seed"
    return [CONFIG[name], dataset, split, learner, law, role, replica, query, stream]


def rng_from_key(key) -> np.random.Generator:
    text = json.dumps(jsonable(key), separators=(",", ":"), allow_nan=False)
    entropy = struct.unpack("<8I", hashlib.sha256(text.encode("utf-8")).digest())
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def seed_from_key(key) -> int:
    return int(rng_from_key(key).integers(0, 2**32, dtype=np.uint32))


def seed_label(section) -> str:
    """Label of the random streams of an experiment; `seed_key` holds its bytes in hexadecimal form."""
    return bytes.fromhex(CONFIG[section]["seed_key"]).decode("ascii")


def keyed_seed(*items, size=4) -> int:
    """Seed of `size` bytes derived from a list of labels; independent of execution order."""
    text = json.dumps(jsonable(items), sort_keys=True)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:size], "little")


def setting_name(dataset, split, learner) -> str:
    return f"{DATASET_NAMES[dataset].lower()}_split{split}_{learner.lower()}"


def write_json(path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(value), indent=1) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_settings(parser):
    """Common command-line options that restrict a run to some settings."""
    parser.add_argument("--datasets", nargs="+", type=int, choices=list(DATASET_NAMES), default=list(DATASET_NAMES))
    parser.add_argument("--splits", nargs="+", type=int, choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--learners", nargs="+", choices=LEARNERS, default=list(LEARNERS))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.settings = [(d, r, l) for d in args.datasets for r in args.splits for l in args.learners]
    return args
