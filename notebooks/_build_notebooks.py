#!/usr/bin/env python3
"""Build the five analysis notebooks with hyphen free markdown narrative."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

HEADER = """# Hospital Length of Stay and Bed Capacity Optimization

**Author:** Krishn Patel  
**Program:** M.Sc. Mathematics, 2025 to 2027  
**Affiliation:** Department of Mathematics, IIT Bombay
"""

SETUP = '''from pathlib import Path
import sys
import json
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import SEED, METRICS_PATH, FIGURES_DIR
sns.set_theme(style="whitegrid")
print("SEED", SEED)
'''


def md(text: str) -> nbf.NotebookNode:
    if "-" in text:
        raise ValueError(f"Hyphen found in markdown: {text[:80]}")
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text)


def write_nb(name: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    nb["cells"] = cells
    path = NB_DIR / name
    path.write_text(nbf.writes(nb), encoding="utf-8")
    print("wrote", path.name)


def notebook_01() -> None:
    cells = [
        md(
            HEADER
            + """
## Notebook 01: Exploratory Data Analysis

This notebook inspects synthetic encounters, unit occupancy, weekend discharge friction, flu season pressure, delayed stays, and boarding cost for the operations leadership engagement.
"""
        ),
        code(SETUP),
        md(
            """## Load synthetic extracts

Confirm encounter volume, unit coverage, and the absence of direct patient identifiers.
"""
        ),
        code(
            '''from src.preprocessing import load_raw
from src.plots import (
    plot_occupancy_timeline,
    plot_los_by_unit,
    plot_weekend_discharges,
    plot_flu_occupancy,
    plot_delay_los,
    plot_boarding_cost_month,
)

admissions, capacity, operations = load_raw()
print(admissions.shape, capacity.shape, operations.shape)
print(admissions.columns.tolist())
admissions.head()
'''
        ),
        md(
            """## Length of stay and occupancy snapshot

Summarize mean stay length, staffed occupancy, delayed discharge share, and boarding totals.
"""
        ),
        code(
            '''completed = admissions[admissions["censored_flag"] == 0]
print("completed encounters", len(completed))
print("mean LOS", round(completed["los_days"].mean(), 3))
print("delay share", round(completed["delayed_discharge_flag"].mean(), 3))
print("mean occupancy", round(operations["occupancy_staffed"].mean(), 3))
print("boarding cost", round(operations["boarding_cost"].sum(), 0))
completed.groupby("unit")["los_days"].describe().round(2)
'''
        ),
        md(
            """## Occupancy timeline and unit stay mix

Hospital census rises in flu months. ICU stays are longer than Surgical stays.
"""
        ),
        code(
            '''plot_occupancy_timeline(operations)
plot_los_by_unit(completed)
from IPython.display import Image, display
display(Image(filename=str(FIGURES_DIR / "01_hospital_census_timeline.png")))
display(Image(filename=str(FIGURES_DIR / "02_los_by_unit.png")))
'''
        ),
        md(
            """## Weekend discharges and flu occupancy

Weekday discharges run well above weekend discharges. Flu season occupancy sits near the staffed ceiling on several units.
"""
        ),
        code(
            '''plot_weekend_discharges(operations)
plot_flu_occupancy(operations)
display(Image(filename=str(FIGURES_DIR / "03_discharges_by_weekday.png")))
display(Image(filename=str(FIGURES_DIR / "04_occupancy_flu_season.png")))
print(operations.groupby("weekend_flag")["discharges"].mean().round(2))
print(operations.groupby("flu_season")["occupancy_staffed"].mean().round(3))
'''
        ),
        md(
            """## Delayed discharges and boarding cost

Delayed stays run longer. Boarding cost concentrates in winter surge months.
"""
        ),
        code(
            '''plot_delay_los(completed)
plot_boarding_cost_month(operations)
display(Image(filename=str(FIGURES_DIR / "05_delay_vs_los.png")))
display(Image(filename=str(FIGURES_DIR / "11_boarding_cost_by_month.png")))
print(completed.groupby("delayed_discharge_flag")["los_days"].mean().round(2))
capacity
'''
        ),
        md(
            """## EDA takeaway

The operating story is already visible: ICU and Telemetry run hot, weekend discharges slow down, Sunday boarding rises, and flu season lifts occupancy. Notebook 02 builds leakage safe features for forecasting.
"""
        ),
    ]
    write_nb("01_exploratory_data_analysis.ipynb", cells)


def notebook_02() -> None:
    cells = [
        md(
            HEADER
            + """
## Notebook 02: Data Preprocessing and Feature Engineering

This notebook builds encounter features for length of stay and daily lag features for occupancy, then writes a chronological holdout split.
"""
        ),
        code(SETUP),
        md(
            """## Build modeling tables

Delay days and weekend holds stay in the encounter table for diagnosis. They are excluded from admission time length of stay predictors.
"""
        ),
        code(
            '''from src.preprocessing import build_processed_dataset, LOS_NUMERIC, LOS_CATEGORICAL, OCC_NUMERIC, OCC_CATEGORICAL

data = build_processed_dataset()
print("LOS cutoff", data["los_cutoff"], "occupancy cutoff", data["occ_cutoff"])
print("LOS train", data["los_train"].shape, "LOS test", data["los_test"].shape)
print("OCC train", data["occ_train"].shape, "OCC test", data["occ_test"].shape)
print("LOS numeric", LOS_NUMERIC)
print("LOS categorical", LOS_CATEGORICAL)
print("OCC numeric", OCC_NUMERIC)
print("OCC categorical", OCC_CATEGORICAL)
'''
        ),
        md(
            """## Encounter feature preview

Admission time fields include unit, acuity, age band, source, weekday, and flu season.
"""
        ),
        code(
            '''cols = ["encounter_id", "unit", "acuity", "age_band", "admission_source", "admit_weekday", "flu_season", "los_days", "delayed_discharge_flag"]
data["encounters"][cols].head()
'''
        ),
        md(
            """## Occupancy lag preview

Each unit day uses prior census, prior admits, prior discharges, and calendar flags.
"""
        ),
        code(
            '''occ_cols = ["date", "unit", "midnight_census", "census_lag1", "census_lag7", "admits_lag1", "discharges_lag1", "weekend_flag", "flu_season"]
data["occupancy"][occ_cols].head(8)
'''
        ),
        md(
            """## Bottleneck table

The bottleneck score combines occupancy, high occupancy days, boarding cost, and congestion cost.
"""
        ),
        code(
            '''data["bottlenecks"]
'''
        ),
        md(
            """## Preprocessing takeaway

The holdout is chronological, covering the last 90 days. That window includes December flu pressure and is the right test for an operations forecast.
"""
        ),
    ]
    write_nb("02_data_preprocessing_and_feature_engineering.ipynb", cells)


def notebook_03() -> None:
    cells = [
        md(
            HEADER
            + """
## Notebook 03: Model Training and Evaluation

This notebook trains length of stay and occupancy forecasts, then compares holdout MAE, RMSE, MAPE, and R2.
"""
        ),
        code(SETUP),
        md(
            """## Fit length of stay models

Admission time features only. Mean baseline is the reference for MAE.
"""
        ),
        code(
            '''from src.preprocessing import build_processed_dataset
from src.modeling import run_los_models, run_occupancy_models
from src.plots import plot_model_mae, plot_actual_vs_pred
from IPython.display import Image, display

data = build_processed_dataset()
los_preds, los_metrics, los_model = run_los_models(data["los_train"], data["los_test"])
pd.DataFrame(los_metrics["by_model"]).T.round(4)
'''
        ),
        md(
            """## Fit occupancy models

Seasonal naive uses last week census. Persist lag uses yesterday census. Tree models add calendar and flow lags.
"""
        ),
        code(
            '''occ_preds, occ_metrics, occ_model = run_occupancy_models(data["occ_train"], data["occ_test"])
print("best LOS", los_metrics["best_model"])
print("best occupancy", occ_metrics["best_model"])
pd.DataFrame(occ_metrics["by_model"]).T.round(4)
'''
        ),
        md(
            """## Holdout error charts

Occupancy models cluster at low MAE. Length of stay remains harder because later delays are not known at admission.
"""
        ),
        code(
            '''plot_model_mae(los_metrics["by_model"], "LOS model MAE on holdout", "06_los_model_mae.png")
plot_model_mae(occ_metrics["by_model"], "Occupancy model MAE on holdout", "07_occupancy_model_mae.png")
plot_actual_vs_pred(occ_preds, occ_metrics["best_model"], "08_occupancy_actual_vs_pred.png", "Occupancy actual versus predicted")
display(Image(filename=str(FIGURES_DIR / "06_los_model_mae.png")))
display(Image(filename=str(FIGURES_DIR / "07_occupancy_model_mae.png")))
display(Image(filename=str(FIGURES_DIR / "08_occupancy_actual_vs_pred.png")))
'''
        ),
        md(
            """## Model takeaway

Gradient Boosting is the occupancy champion and beats seasonal naive by a wide MAE gap. Length of stay gains versus the mean baseline are smaller, which is expected without discharge process fields.
"""
        ),
    ]
    write_nb("03_model_training_and_evaluation.ipynb", cells)


def notebook_04() -> None:
    cells = [
        md(
            HEADER
            + """
## Notebook 04: Optimization and Statistical Analysis

This notebook tests weekend, flu, and delay effects, then solves the bed and staffing capacity linear program for the 14 day planning window.
"""
        ),
        code(SETUP),
        md(
            """## Statistical checks

Mann Whitney tests compare weekday and weekend discharges, flu and non flu occupancy, and delayed versus on time stays.
"""
        ),
        code(
            '''from src.preprocessing import load_raw, build_encounter_features
from src.stats_analysis import (
    weekend_discharge_test,
    flu_occupancy_test,
    delay_los_test,
    weekend_census_pressure,
    boarding_cost_summary,
)

admissions, capacity, operations = load_raw()
encounters = build_encounter_features(admissions)
print(weekend_discharge_test(operations))
print(flu_occupancy_test(operations))
print(delay_los_test(encounters))
print(weekend_census_pressure(operations))
print({k: v for k, v in boarding_cost_summary(operations).items() if k != "monthly"})
'''
        ),
        md(
            """## Planning demand from the occupancy forecast

The last 14 days of the study window supply p90 forecast census by unit. That peak demand drives the capacity plan.
"""
        ),
        code(
            '''from src.preprocessing import build_processed_dataset
from src.modeling import run_occupancy_models, occupancy_forecast_window
from src.optimization import peak_demand_table, current_policy_cost, optimize_capacity, savings_vs_baseline
from src.config import PLANNING_DAYS

data = build_processed_dataset()
_, occ_metrics, occ_model = run_occupancy_models(data["occ_train"], data["occ_test"])
max_date = data["occupancy"]["date"].max()
start = max_date - pd.Timedelta(days=PLANNING_DAYS - 1)
forecast = occupancy_forecast_window(data["occupancy"], occ_model, start, max_date)
demand = peak_demand_table(forecast, data["capacity"])
demand
'''
        ),
        md(
            """## Bed and staffing linear program

Decision variables cover staffed beds, surge beds, overtime nurse hours, uncovered peak census, and weekend discharge teams. The objective prices flex beds, surge, overtime, boarding, and planner coverage.
"""
        ),
        code(
            '''plan, opt = optimize_capacity(demand, data["capacity"])
base = current_policy_cost(demand, data["capacity"])
savings = savings_vs_baseline(base, opt)
print(opt)
print(base)
print(savings)
plan
'''
        ),
        md(
            """## Capacity plan charts

The plan staffs licensed beds on the hot units and uses surge only where peak demand still exceeds licensed capacity.
"""
        ),
        code(
            '''from src.plots import plot_staffing_plan, plot_congestion_vs_plan, plot_bottleneck
from IPython.display import Image, display

plot_bottleneck(data["bottlenecks"])
plot_staffing_plan(plan)
plot_congestion_vs_plan(savings, savings)
display(Image(filename=str(FIGURES_DIR / "09_unit_bottleneck_score.png")))
display(Image(filename=str(FIGURES_DIR / "10_staffed_beds_plan.png")))
display(Image(filename=str(FIGURES_DIR / "12_congestion_cost_policy.png")))
'''
        ),
        md(
            """## Optimization takeaway

Weekend discharge friction and flu occupancy are statistically clear. The linear program covers planning demand by staffing licensed beds, adding limited surge and overtime, and rostering weekend discharge teams at lower incremental cost than the current overflow heavy policy.
"""
        ),
    ]
    write_nb("04_optimization_and_statistical_analysis.ipynb", cells)


def notebook_05() -> None:
    cells = [
        md(
            HEADER
            + """
## Notebook 05: Business Insights and Recommendations

This notebook translates forecast, bottleneck, boarding cost, and capacity plan results into an executive narrative and a 90 day operations roadmap.
"""
        ),
        code(SETUP),
        md(
            """## Executive snapshot

Load pipeline metrics and present occupancy skill, bottleneck unit, boarding cost, and planning window savings.
"""
        ),
        code(
            '''metrics = json.loads(METRICS_PATH.read_text())
occ = metrics["occupancy_models"][metrics["best_occupancy_model"]]
los = metrics["los_models"][metrics["best_los_model"]]
opt = metrics["optimization"]
summary = pd.DataFrame([
    {"item": "Encounters", "value": metrics["n_encounters"]},
    {"item": "Mean LOS days", "value": metrics["mean_los_days"]},
    {"item": "Mean staffed occupancy", "value": metrics["mean_occupancy_staffed"]},
    {"item": "Occupancy MAE", "value": occ["mae"]},
    {"item": "Occupancy R2", "value": occ["r2"]},
    {"item": "LOS MAE", "value": los["mae"]},
    {"item": "Bottleneck unit", "value": metrics["bottleneck_unit"]},
    {"item": "Boarding cost", "value": metrics["boarding"]["boarding_cost_total"]},
    {"item": "Window cost reduction pct", "value": opt["window_cost_reduction_pct"]},
])
summary
'''
        ),
        md(
            """## Bottleneck units and boarding cost

ICU leads the bottleneck score. Telemetry is second. Surgical is the flex unit with spare staffed capacity outside peak days.
"""
        ),
        code(
            '''pd.DataFrame(metrics["bottlenecks"])[["unit", "mean_occupancy", "share_days_over_95", "boarding_cost", "congestion_cost", "bottleneck_score"]]
'''
        ),
        md(
            """## 90 day operations roadmap

Days 1 to 30: daily occupancy huddle, boarding dashboard, Friday ready tracking, and delay reason codes.

Days 31 to 60: staff licensed beds on ICU, Telemetry, MedSurg, and Surgical to the linear program, then roster weekend discharge teams.

Days 61 to 90: flu surge triggers at 90 and 95 percent occupancy, weekly delay bed day review, and KPI freeze for LOS, Sunday occupancy, boarding hours, and overflow cost.
"""
        ),
        code(
            '''from IPython.display import Image, display
display(Image(filename=str(FIGURES_DIR / "09_unit_bottleneck_score.png")))
display(Image(filename=str(FIGURES_DIR / "12_congestion_cost_policy.png")))
print("weekend discharge", metrics["statistics"]["weekend_discharge"])
print("flu occupancy", metrics["statistics"]["flu_occupancy"])
print("delay LOS", metrics["statistics"]["delay_los"])
'''
        ),
        md(
            """## Resume ready pointers

Five bullets, each 105 to 120 characters, for a consulting or analytics resume.
"""
        ),
        code(
            '''pointers = json.loads((ROOT / "outputs" / "resume_pointers.json").read_text())
for bullet, n in zip(pointers["bullets"], pointers["char_counts"]):
    print(n, bullet)
    assert 105 <= n <= 120
    assert n == len(bullet)
'''
        ),
        md(
            """## Recommendation

Leadership should treat ICU as the first capacity constraint, staff licensed beds before paying overflow rates, and attack weekend discharge friction with dedicated weekend teams. Delay bed days are large enough to fund a discharge process redesign alongside the staffing plan.
"""
        ),
    ]
    write_nb("05_business_insights_and_recommendations.ipynb", cells)


def main() -> None:
    notebook_01()
    notebook_02()
    notebook_03()
    notebook_04()
    notebook_05()


if __name__ == "__main__":
    main()
