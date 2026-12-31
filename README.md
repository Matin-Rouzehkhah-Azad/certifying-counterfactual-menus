# Certifying counterfactual menus under a specified model-retraining procedure

Code for the experiments and analyses of the paper *Certifying counterfactual menus under a specified model-retraining procedure: An exact joint-failure score with established tolerance calibration* by Matin Rouzehkhah Azad and Beatrice Molteni (University of Bergamo).

A counterfactual menu offers a person several alternative profile changes, each of which leads to a favorable decision. The menu fails when a retrained classifier rejects at least one of its options. DIRECT computes an exact joint-failure score for every retrained classifier and calibrates it with an order-statistic tolerance limit. The experiments compare DIRECT with menu-restricted deterioration control (RSC), other certified rules and uncertified controls on Adult, South German Credit (SGC) and Default of Credit Card Clients.

## Contents

| Folder | Content |
|---|---|
| `cfmenus/` | Library: data, features, models, candidate search, certification rules, risk intervals, costs, action limits, simulation, full-pipeline retraining |
| `config/experiment.json` | Datasets, hyperparameter grids, model numbers, certification levels and seeds |
| `experiments/` | One script per experiment |
| `analysis/` | Result tables and Figure 2 |
| `results/` | Result tables of the paper as CSV files, and Figure 2 |
| `data/raw/` | Place of the source data (not included) |

The certification rules, including DIRECT and RSC, are in `cfmenus/rules.py`.

## Installation

Python 3.11 to 3.13 is required. The results were computed with the package versions in `requirements.txt`.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The datasets are available from the UCI Machine Learning Repository. Save these files in `data/raw/`:

| Dataset | Source | Files in `data/raw/` |
|---|---|---|
| Adult | <https://archive.ics.uci.edu/dataset/2/adult> | `adult.data`, `adult.test` |
| South German Credit (update) | <https://archive.ics.uci.edu/dataset/573/south+german+credit+update> | `SouthGermanCredit.asc` |
| Default of Credit Card Clients | <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients> | `default_uci_data.csv`, which is <https://archive.ics.uci.edu/static/public/350/data.csv> under a new name |

## Running the experiments

Run the scripts from the main folder in this order. Steps 1 and 2 come first; `action_limits.py` must precede `new_calibration_banks.py`.

```
python experiments/prepare.py                    # step 1: parameters, first-stage models, candidate pools
python experiments/main_evaluation.py            # step 2: certification and evaluation of all rules
python experiments/priority_sensitivity.py
python experiments/alternative_costs.py
python experiments/action_limits.py
python experiments/new_calibration_banks.py
python experiments/full_pipeline_retraining.py
python experiments/retraining_laws.py
python experiments/simulation.py

python analysis/tables.py
python analysis/figures.py
```

An experimental setting is a dataset, one of three data splits and a learner (random forest `RF` or histogram gradient boosting `HGB`). Most scripts accept options that restrict a run, for example

```
python experiments/prepare.py --datasets 573 --splits 1 --learners HGB
python experiments/main_evaluation.py --datasets 573 --splits 1 --learners HGB
```

with dataset numbers 2 (Adult), 573 (SGC) and 350 (Default). The option `--threads` sets the number of threads. `analysis/tables.py` needs the outputs of all 18 settings.

The full experiments retrain many classifiers: 14,382 in the main evaluation, 35,820 for the new calibration banks and 14,382 complete pipelines, each also refitted with the original encoding and parameters. Outputs go to `outputs/`. Saved predictions are reused when a script is started again.

Every random stream is derived from the fixed labels and seeds in the code and in `config/experiment.json`. The values `seed_key` in that file are labels in hexadecimal form. Changing a label or a seed changes the random draws.

## Results

The files in `results/` were computed with this code from the predictions of the retrained classifiers used in the paper. These predictions are not included because of their size; the scripts above fit the classifiers again.

Operating points are written as policy/number of calibration models. The letter and number of the policy give the pool and its maximum size: A is the original pool, G the larger regenerated pool and C the pool under constrained profiles.

| In the paper | File in `results/` |
|---|---|
| Table 4 | `main_evaluation/operating_points.csv` |
| Table 5 | `main_evaluation/saving_magnitudes.csv` |
| Figure 2 | `figures/Figure_2.pdf`, from `main_evaluation/settings.csv` and `main_evaluation/gains_by_setting.csv` |
| Table S1 | `main_evaluation/settings.csv` |
| Table S2 | `main_evaluation/rules_by_setting.csv` |
| Table S3 | `main_evaluation/transitions.csv` |
| Tables S4 and S5 | `simulation.csv` |
| Table S6 | `retraining_laws/joint_risk.csv`, `retraining_laws/margin_shift.csv` |
| Tables S7 to S9 | `priority_sensitivity/comparators.csv` |
| Table S10 | `priority_sensitivity/priorities.csv` |
| Table S11 | `priority_sensitivity/default_composition.csv`, `priority_sensitivity/default_example.csv` |
| Table S12 | `alternative_costs/fixed_costs.csv`, `alternative_costs/weighted_costs.csv` |
| Table S13 | `new_calibration_banks/limits.csv` |
| Tables S14 and S15 | `new_calibration_banks/counts.csv` |
| Table S16 | `full_pipeline_retraining/four_banks.csv` |
| Tables S17 and S18 | `full_pipeline_retraining/original_menus.csv` |
| Table S19 | `full_pipeline_retraining/matched_totals.csv` |
| Table S20 | `full_pipeline_retraining/menu_changes.csv` |
| Table S21 | `full_pipeline_retraining/selection.csv` |
| Table S22 | `main_evaluation/ten_rules.csv` |

The intervals in `retraining_laws/joint_risk.csv` are computed from the full predictions. For Adult menus with several recipients, Table S6 prints conservative intervals computed from the rounded mean, so an endpoint can differ by up to 0.03 percentage points. Joint failure and recipient numbers are identical.

Tables 1 to 3 and Figure 1 contain no experimental results. The other files in `results/` hold secondary results, such as other certification levels, paired risk intervals of every setting and the DIRECT–RSC outcome of every instance.
