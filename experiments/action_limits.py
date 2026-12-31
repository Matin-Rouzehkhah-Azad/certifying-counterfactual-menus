"""Candidate pools under the graded action limits L1, L2 and L3 (Adult and SGC). Requires step 1."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.limits import LEVELS, LIMITS, limited_pools, training_values
from cfmenus.setting import load_setting
from cfmenus.utils import parse_settings, setting_name, write_json


def run(identity):
    setting = load_setting(*identity, models=True)
    values, rows = training_values(setting), []
    for query in setting["queries"]:
        pools, counts = limited_pools(setting, query, values)
        rows.append({"query_id": query["query_id"], "counts": counts, "pools": pools})
    write_json(setting["folder"] / "limited_pools.json", rows)
    print(setting_name(*identity), "queries with candidates:",
          {level: sum(bool(row["pools"][level]) for row in rows) for level in LEVELS}, "of", len(rows), flush=True)


if __name__ == "__main__":
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    for identity in args.settings:
        if identity[0] in LIMITS:
            run(identity)
