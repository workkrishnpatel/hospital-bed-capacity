"""
Statistical checks for weekend, flu, and delay effects.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def weekend_discharge_test(operations: pd.DataFrame) -> dict:
    weekday = operations.loc[operations["weekend_flag"] == 0, "discharges"]
    weekend = operations.loc[operations["weekend_flag"] == 1, "discharges"]
    stat, pvalue = stats.mannwhitneyu(weekday, weekend, alternative="greater")
    return {
        "weekday_mean_discharges": round(float(weekday.mean()), 3),
        "weekend_mean_discharges": round(float(weekend.mean()), 3),
        "discharge_gap": round(float(weekday.mean() - weekend.mean()), 3),
        "mannwhitney_u": round(float(stat), 3),
        "pvalue": float(pvalue),
        "weekend_discharge_rate_ratio": round(float(weekend.mean() / weekday.mean()), 4),
    }


def flu_occupancy_test(operations: pd.DataFrame) -> dict:
    flu = operations.loc[operations["flu_season"] == 1, "occupancy_staffed"]
    base = operations.loc[operations["flu_season"] == 0, "occupancy_staffed"]
    stat, pvalue = stats.mannwhitneyu(flu, base, alternative="greater")
    return {
        "flu_mean_occupancy": round(float(flu.mean()), 4),
        "nonflu_mean_occupancy": round(float(base.mean()), 4),
        "occupancy_lift": round(float(flu.mean() - base.mean()), 4),
        "mannwhitney_u": round(float(stat), 3),
        "pvalue": float(pvalue),
    }


def delay_los_test(encounters: pd.DataFrame) -> dict:
    delayed = encounters.loc[encounters["delayed_discharge_flag"] == 1, "los_days"]
    ontime = encounters.loc[encounters["delayed_discharge_flag"] == 0, "los_days"]
    stat, pvalue = stats.mannwhitneyu(delayed, ontime, alternative="greater")
    extra = float(delayed.mean() - ontime.mean())
    bed_days = float(encounters["delay_days"].sum())
    return {
        "delayed_mean_los": round(float(delayed.mean()), 3),
        "ontime_mean_los": round(float(ontime.mean()), 3),
        "los_gap_days": round(extra, 3),
        "delay_share": round(float(encounters["delayed_discharge_flag"].mean()), 4),
        "total_delay_bed_days": round(bed_days, 1),
        "mannwhitney_u": round(float(stat), 3),
        "pvalue": float(pvalue),
    }


def weekend_census_pressure(operations: pd.DataFrame) -> dict:
    sunday = operations.loc[operations["weekday"] == 6, "occupancy_staffed"]
    tuesday = operations.loc[operations["weekday"] == 1, "occupancy_staffed"]
    sunday_board = operations.loc[operations["weekday"] == 6, "boarding_hours"]
    tuesday_board = operations.loc[operations["weekday"] == 1, "boarding_hours"]
    return {
        "sunday_mean_occupancy": round(float(sunday.mean()), 4),
        "tuesday_mean_occupancy": round(float(tuesday.mean()), 4),
        "sunday_occupancy_lift": round(float(sunday.mean() - tuesday.mean()), 4),
        "sunday_mean_boarding_hours": round(float(sunday_board.mean()), 3),
        "tuesday_mean_boarding_hours": round(float(tuesday_board.mean()), 3),
    }


def boarding_cost_summary(operations: pd.DataFrame) -> dict:
    monthly = (
        operations.assign(month=operations["date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)[["boarding_cost", "overflow_cost", "overtime_cost"]]
        .sum()
    )
    return {
        "boarding_cost_total": round(float(operations["boarding_cost"].sum()), 2),
        "overflow_cost_total": round(float(operations["overflow_cost"].sum()), 2),
        "overtime_cost_total": round(float(operations["overtime_cost"].sum()), 2),
        "congestion_cost_total": round(float(operations["total_congestion_cost"].sum()), 2),
        "boarding_hours_total": round(float(operations["boarding_hours"].sum()), 2),
        "peak_month_boarding_cost": round(float(monthly["boarding_cost"].max()), 2),
        "peak_month": str(monthly.loc[monthly["boarding_cost"].idxmax(), "month"]),
        "n_days": int(operations["date"].nunique()),
        "monthly": monthly.round(2).to_dict(orient="records"),
    }


def correlation_delay_boarding(encounters: pd.DataFrame) -> dict:
    if encounters["delay_days"].std() == 0 or encounters["boarding_days"].std() == 0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(encounters["delay_days"], encounters["boarding_days"])[0, 1])
    return {"delay_boarding_corr": round(rho, 4)}
