"""Step 1: clean the data, select parameters, fit the first-stage models and build the candidate pools."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.setting import prepare
from cfmenus.utils import parse_settings, setting_name

if __name__ == "__main__":
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    for identity in args.settings:
        queries = prepare(*identity, threads=args.threads)
        sizes = {policy: sum(len(q["pools"][policy]) for q in queries) for policy in queries[0]["pools"]}
        print(setting_name(*identity), "queries:", len(queries), "candidates:", sizes, flush=True)
