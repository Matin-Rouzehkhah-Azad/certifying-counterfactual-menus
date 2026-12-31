"""Exact-risk simulation: 28 scenarios with 10,000 calibration banks each."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.setting import OUTPUTS
from cfmenus.simulation import scenarios, simulate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.concat(pool.map(simulate, scenarios()), ignore_index=True)
    OUTPUTS.mkdir(exist_ok=True)
    table.to_csv(OUTPUTS / "simulation.csv", index=False)
    print(table.groupby("method").unsafe_issuance.max().to_string())
