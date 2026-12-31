"""Figure 2: issuance, beneficiaries, extra patterns and joint-risk increments of every setting."""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cfmenus.utils import DATASET_NAMES, ROOT, SETTINGS

RESULTS = ROOT / "results"
ARMS = (("A20/99", "A20/99 (primary)", "#1f5fa8", "o", 0.17), ("G50/199", "G50/199 (key secondary)", "#d98a00", "s", -0.17))
PANELS = ("(a) Issued", "(b) Strict cost\nbenefit", "(c) Extra feature-\ndirection patterns", "(d) Joint-risk\nincrement")


def load():
    """Percentages of eligible instances and risk increments, indexed by operating point and setting."""
    index = ["operating_point", "dataset", "split", "learner"]
    table = pd.read_csv(RESULTS / "main_evaluation/settings.csv").set_index(index)
    gains = pd.read_csv(RESULTS / "main_evaluation/gains_by_setting.csv")
    patterns = gains[gains.gain_metric == "pattern_gain"].set_index(index).strict_gain_queries
    shares = pd.DataFrame({"issued": table.issued, "cheaper": table.cheaper, "patterns": patterns})
    return table, shares.mul(100).div(table.eligible, axis=0)


def draw(path):
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "pdf.fonttype": 42})
    table, shares = load()
    keys = [(DATASET_NAMES[d], split, learner) for d, split, learner in SETTINGS]
    figure, axes = plt.subplots(1, 4, figsize=(6.6, 4.6), sharey=True, gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    for point, label, color, marker, offset in ARMS:
        for y, key in enumerate(keys):
            for axis, column in zip(axes, ("issued", "cheaper", "patterns")):
                value = shares.loc[(point, *key), column]
                axis.hlines(y + offset, 0, value, color=color, alpha=0.35, linewidth=1.4)
                axis.plot(value, y + offset, marker, color=color, markersize=4.2, label=label if y == 0 else None)
            row = table.loc[(point, *key)]
            if row.issued:
                errors = [[row.increment - row.increment_low], [row.increment_high - row.increment]]
                axes[3].errorbar(row.increment, y + offset, xerr=errors, fmt=marker, color=color, markersize=4.2,
                                 elinewidth=1.1)
    for axis, title in zip(axes, PANELS):
        axis.set_title(title, fontsize=8.5, loc="left")
        axis.set_xlabel("DIRECT\N{MINUS SIGN}RSC, pp (95% CI)" if axis is axes[3] else "% of eligible")
        axis.set_xlim(left=-0.2 if axis is axes[3] else 0)
        axis.grid(axis="x", color="#e3e3e3", linewidth=0.6)
        axis.set_axisbelow(True)
        for border in (5.5, 11.5):
            axis.axhline(border, color="#999999", linewidth=0.6)
    axes[3].axvline(0, color="#444444", linestyle="--", linewidth=0.8)
    axes[0].set_yticks(range(len(keys)), [f"{d}/{learner}/{split}" for d, split, learner in keys])
    axes[0].invert_yaxis()
    figure.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.955))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)


if __name__ == "__main__":
    draw(RESULTS / "figures" / "Figure_2.pdf")
    print("figure written to", RESULTS / "figures")
