"""
Figure helpers for the hospital capacity project.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_occupancy_timeline(operations: pd.DataFrame) -> Path:
    daily = operations.groupby("date", as_index=False)["midnight_census"].sum()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(daily["date"], daily["midnight_census"], color="#1f4e79")
    ax.set_title("Hospital midnight census")
    ax.set_xlabel("Date")
    ax.set_ylabel("Occupied beds")
    return _save(fig, "01_hospital_census_timeline.png")


def plot_los_by_unit(encounters: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=encounters, x="unit", y="los_days", ax=ax, color="#4c78a8")
    ax.set_title("Length of stay by unit")
    ax.set_xlabel("Unit")
    ax.set_ylabel("LOS days")
    return _save(fig, "02_los_by_unit.png")


def plot_weekend_discharges(operations: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    sns.barplot(
        data=operations,
        x="weekday_name",
        y="discharges",
        order=order,
        ax=ax,
        color="#f58518",
        errorbar=None,
    )
    ax.set_title("Mean discharges by weekday")
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Discharges")
    return _save(fig, "03_discharges_by_weekday.png")


def plot_flu_occupancy(operations: pd.DataFrame) -> Path:
    tmp = operations.copy()
    tmp["season"] = tmp["flu_season"].map({0: "Non flu", 1: "Flu season"})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=tmp, x="unit", y="occupancy_staffed", hue="season", ax=ax)
    ax.set_title("Staffed occupancy by unit and flu season")
    ax.set_xlabel("Unit")
    ax.set_ylabel("Occupancy")
    return _save(fig, "04_occupancy_flu_season.png")


def plot_delay_los(encounters: pd.DataFrame) -> Path:
    tmp = encounters.copy()
    tmp["delay_status"] = tmp["delayed_discharge_flag"].map({0: "On time", 1: "Delayed"})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(data=tmp, x="delay_status", y="los_days", ax=ax, color="#54a24b")
    ax.set_title("LOS for delayed versus on time discharges")
    ax.set_xlabel("Discharge status")
    ax.set_ylabel("LOS days")
    return _save(fig, "05_delay_vs_los.png")


def plot_model_mae(metrics: dict, title: str, name: str) -> Path:
    rows = [{"model": k, "mae": v["mae"]} for k, v in metrics.items()]
    df = pd.DataFrame(rows).sort_values("mae")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=df, x="mae", y="model", ax=ax, color="#4c78a8")
    ax.set_title(title)
    ax.set_xlabel("MAE")
    ax.set_ylabel("Model")
    return _save(fig, name)


def plot_actual_vs_pred(pred_df: pd.DataFrame, model: str, name: str, title: str) -> Path:
    grp = pred_df[pred_df["model"] == model]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(grp["y_true"], grp["y_pred"], alpha=0.35, s=16, color="#1f4e79")
    lo = min(grp["y_true"].min(), grp["y_pred"].min())
    hi = max(grp["y_true"].max(), grp["y_pred"].max())
    ax.plot([lo, hi], [lo, hi], color="#e45756", linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    return _save(fig, name)


def plot_bottleneck(bottlenecks: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=bottlenecks, x="bottleneck_score", y="unit", ax=ax, color="#e45756")
    ax.set_title("Unit bottleneck score")
    ax.set_xlabel("Score")
    ax.set_ylabel("Unit")
    return _save(fig, "09_unit_bottleneck_score.png")


def plot_staffing_plan(plan: pd.DataFrame) -> Path:
    melted = plan.melt(
        id_vars=["unit"],
        value_vars=["baseline_staffed_beds", "optimized_staffed_beds"],
        var_name="policy",
        value_name="beds",
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=melted, x="unit", y="beds", hue="policy", ax=ax)
    ax.set_title("Baseline versus optimized staffed beds")
    ax.set_xlabel("Unit")
    ax.set_ylabel("Staffed beds")
    return _save(fig, "10_staffed_beds_plan.png")


def plot_boarding_cost_month(operations: pd.DataFrame) -> Path:
    monthly = (
        operations.assign(month=operations["date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)["boarding_cost"]
        .sum()
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(monthly["month"], monthly["boarding_cost"], color="#b279a2")
    ax.set_title("Monthly boarding cost")
    ax.set_xlabel("Month")
    ax.set_ylabel("Boarding cost USD")
    ax.tick_params(axis="x", rotation=45)
    return _save(fig, "11_boarding_cost_by_month.png")


def plot_congestion_vs_plan(base: dict, opt: dict) -> Path:
    df = pd.DataFrame(
        [
            {"policy": "Current policy", "cost": base["baseline_window_cost"]},
            {"policy": "Optimized plan", "cost": opt["optimized_window_cost"]},
        ]
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.barplot(data=df, x="policy", y="cost", ax=ax, color="#72b7b2")
    ax.set_title("Planning window congestion cost")
    ax.set_xlabel("Policy")
    ax.set_ylabel("Cost USD")
    return _save(fig, "12_congestion_cost_policy.png")
