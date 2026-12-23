"""
End to end pipeline: features, forecasts, statistics, and capacity LP.

Author: Krishn Patel
Program: M.Sc. Mathematics, 2025 to 2027
Affiliation: Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.config import (
    FIGURES_DIR,
    LOS_PREDICTIONS_CSV,
    OCC_FORECAST_CSV,
    OUTPUTS_DIR,
    PLANNING_DAYS,
    SEED,
)
from src.metrics import save_metrics
from src.modeling import occupancy_forecast_window, run_los_models, run_occupancy_models
from src.optimization import (
    current_policy_cost,
    optimize_capacity,
    peak_demand_table,
    save_plan,
    savings_vs_baseline,
)
from src.plots import (
    plot_actual_vs_pred,
    plot_boarding_cost_month,
    plot_bottleneck,
    plot_congestion_vs_plan,
    plot_delay_los,
    plot_flu_occupancy,
    plot_los_by_unit,
    plot_model_mae,
    plot_occupancy_timeline,
    plot_staffing_plan,
    plot_weekend_discharges,
)
from src.preprocessing import build_processed_dataset
from src.stats_analysis import (
    boarding_cost_summary,
    correlation_delay_boarding,
    delay_los_test,
    flu_occupancy_test,
    weekend_census_pressure,
    weekend_discharge_test,
)


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (10, 5)
    plt.rcParams["axes.titlesize"] = 12


def run_pipeline() -> dict:
    _setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    data = build_processed_dataset()
    encounters = data["encounters"]
    operations = data["operations"]
    capacity = data["capacity"]

    los_preds, los_metrics, los_model = run_los_models(data["los_train"], data["los_test"])
    occ_preds, occ_metrics, occ_model = run_occupancy_models(data["occ_train"], data["occ_test"])
    los_preds.to_csv(LOS_PREDICTIONS_CSV, index=False)
    occ_preds.to_csv(OUTPUTS_DIR / "occupancy_predictions.csv", index=False)

    max_date = data["occupancy"]["date"].max()
    start = max_date - pd.Timedelta(days=PLANNING_DAYS - 1)
    forecast = occupancy_forecast_window(data["occupancy"], occ_model, start, max_date)
    forecast_out = forecast[["date", "unit", "midnight_census", "forecast_census"]].copy()
    forecast_out.to_csv(OCC_FORECAST_CSV, index=False)

    demand = peak_demand_table(forecast, capacity)
    demand.to_csv(OUTPUTS_DIR / "planning_demand.csv", index=False)
    plan, opt_summary = optimize_capacity(demand, capacity)
    save_plan(plan)
    baseline = current_policy_cost(demand, capacity)
    savings = savings_vs_baseline(baseline, opt_summary)

    stats = {
        "weekend_discharge": weekend_discharge_test(operations),
        "flu_occupancy": flu_occupancy_test(operations),
        "delay_los": delay_los_test(encounters),
        "weekend_census": weekend_census_pressure(operations),
        "boarding": boarding_cost_summary(operations),
        "delay_boarding": correlation_delay_boarding(encounters),
    }

    bottleneck_unit = str(data["bottlenecks"].iloc[0]["unit"])
    metrics = {
        "seed": SEED,
        "n_encounters": int(len(data["admissions"])),
        "n_completed_encounters": int(len(encounters)),
        "n_daily_rows": int(len(operations)),
        "n_units": int(operations["unit"].nunique()),
        "mean_los_days": round(float(encounters["los_days"].mean()), 3),
        "mean_occupancy_staffed": round(float(operations["occupancy_staffed"].mean()), 4),
        "delayed_discharge_share": round(float(encounters["delayed_discharge_flag"].mean()), 4),
        "holdout_days": 90,
        "los_cutoff": data["los_cutoff"],
        "occ_cutoff": data["occ_cutoff"],
        "los_models": los_metrics["by_model"],
        "best_los_model": los_metrics["best_model"],
        "occupancy_models": occ_metrics["by_model"],
        "best_occupancy_model": occ_metrics["best_model"],
        "bottleneck_unit": bottleneck_unit,
        "bottlenecks": data["bottlenecks"].to_dict(orient="records"),
        "statistics": {
            "weekend_discharge": stats["weekend_discharge"],
            "flu_occupancy": stats["flu_occupancy"],
            "delay_los": stats["delay_los"],
            "weekend_census": stats["weekend_census"],
            "delay_boarding_corr": stats["delay_boarding"]["delay_boarding_corr"],
        },
        "boarding": {
            k: v for k, v in stats["boarding"].items() if k != "monthly"
        },
        "optimization": {
            **opt_summary,
            **baseline,
            **savings,
        },
        "planning_demand": demand.to_dict(orient="records"),
    }
    save_metrics(metrics)

    plot_occupancy_timeline(operations)
    plot_los_by_unit(encounters)
    plot_weekend_discharges(operations)
    plot_flu_occupancy(operations)
    plot_delay_los(encounters)
    plot_model_mae(los_metrics["by_model"], "LOS model MAE on holdout", "06_los_model_mae.png")
    plot_model_mae(
        occ_metrics["by_model"], "Occupancy model MAE on holdout", "07_occupancy_model_mae.png"
    )
    plot_actual_vs_pred(
        occ_preds,
        occ_metrics["best_model"],
        "08_occupancy_actual_vs_pred.png",
        "Occupancy actual versus predicted",
    )
    plot_bottleneck(data["bottlenecks"])
    plot_staffing_plan(plan)
    plot_boarding_cost_month(operations)
    plot_congestion_vs_plan(savings, savings)
    return metrics
