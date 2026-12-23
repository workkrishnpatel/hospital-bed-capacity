"""
Bed and staffing capacity linear program.

Author: Krishn Patel
Program: M.Sc. Mathematics, 2025 to 2027
Affiliation: Department of Mathematics, IIT Bombay

Decision variables per unit:
  B_u = staffed beds
  G_u = surge beds opened
  O_u = overtime RN hours
  U_u = uncovered peak census (boarding proxy)

Hospital wide:
  W = weekend discharge teams

Minimize staffing, surge, overtime, planner, and boarding cost subject to
peak occupancy coverage, licensed capacity, nurse ratios, and a staffing budget.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pulp

from src.config import OUTPUTS_DIR, PLANNING_DAYS, STAFFING_PLAN_CSV

BOARDING_PENALTY_MULT = 2.40
WEEKEND_TEAM_PEAK_RELIEF = 0.008
MAX_WEEKEND_TEAMS = 2
BUDGET_UPLIFT = 1.12


def peak_demand_table(forecast: pd.DataFrame, capacity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for unit, grp in forecast.groupby("unit"):
        cap = capacity.loc[capacity["unit"] == unit].iloc[0]
        p90 = float(grp["forecast_census"].quantile(0.90))
        peak = float(grp["forecast_census"].max())
        rows.append(
            {
                "unit": unit,
                "p90_forecast_census": round(p90, 3),
                "peak_forecast_census": round(peak, 3),
                "planning_demand": round(max(p90, peak * 0.92), 3),
                "staffed_beds": int(cap["staffed_beds"]),
                "licensed_beds": int(cap["licensed_beds"]),
                "surge_beds": int(cap["surge_beds"]),
            }
        )
    return pd.DataFrame(rows)


def baseline_daily_cost(capacity: pd.DataFrame) -> float:
    total = 0.0
    for rec in capacity.itertuples(index=False):
        rn = rec.weekday_rn_day + rec.weekday_rn_night
        total += rn * rec.shift_hours * rec.rn_hourly_cost
        total += rec.discharge_planner_fte * rec.planner_shift_cost
    return float(total)


def optimize_capacity(
    demand: pd.DataFrame,
    capacity: pd.DataFrame,
    solver_msg: bool = False,
) -> tuple[pd.DataFrame, dict]:
    units = demand["unit"].tolist()
    cap = capacity.set_index("unit")
    dem = demand.set_index("unit")

    prob = pulp.LpProblem("hospital_bed_staffing_capacity", pulp.LpMinimize)
    B = pulp.LpVariable.dicts("staffed", units, lowBound=0, cat="Integer")
    G = pulp.LpVariable.dicts("surge", units, lowBound=0, cat="Integer")
    O = pulp.LpVariable.dicts("overtime", units, lowBound=0, cat="Continuous")
    U = pulp.LpVariable.dicts("uncovered", units, lowBound=0, cat="Continuous")
    W = pulp.LpVariable("weekend_teams", lowBound=0, upBound=MAX_WEEKEND_TEAMS, cat="Integer")

    cost_terms = []
    for unit in units:
        row = cap.loc[unit]
        flex_cost = float(row["flex_bed_open_cost"])
        surge_cost = float(row["overflow_cost_per_day"])
        ot_cost = float(row["ot_hourly_cost"])
        board_cost = float(row["boarding_cost_per_day"]) * BOARDING_PENALTY_MULT
        baseline_beds = int(row["staffed_beds"])
        # Opening beds above the current staffed level has a daily flex cost.
        extra_beds = pulp.LpVariable(f"extra_beds_{unit}", lowBound=0, cat="Continuous")
        close_beds = pulp.LpVariable(f"close_beds_{unit}", lowBound=0, cat="Continuous")
        prob += extra_beds >= B[unit] - baseline_beds
        prob += close_beds >= baseline_beds - B[unit]
        cost_terms.append(flex_cost * extra_beds)
        cost_terms.append(0.15 * flex_cost * close_beds)
        cost_terms.append(surge_cost * G[unit])
        cost_terms.append(ot_cost * O[unit])
        cost_terms.append(board_cost * U[unit])

        licensed = int(row["licensed_beds"])
        surge_max = int(row["surge_beds"])
        min_beds = max(8, baseline_beds - 4)
        prob += B[unit] >= min_beds, f"min_beds_{unit}"
        prob += B[unit] <= licensed, f"licensed_{unit}"
        prob += G[unit] <= surge_max, f"surge_cap_{unit}"

        relief = WEEKEND_TEAM_PEAK_RELIEF * W
        planning_demand = float(dem.loc[unit, "planning_demand"])
        # Weekend teams free Monday peak by accelerating Friday and Saturday discharges.
        prob += (
            B[unit] + G[unit] + U[unit] >= planning_demand * (1.0 - relief),
            f"cover_{unit}",
        )

        patients_per_rn = float(row["patients_per_rn"])
        planning_demand = float(dem.loc[unit, "planning_demand"])
        # Two 12 hour shifts must cover the planning census at the unit nurse ratio.
        rn_needed_hours = 2.0 * 12.0 * planning_demand / patients_per_rn
        baseline_rn_hours = (row["weekday_rn_day"] + row["weekday_rn_night"]) * row["shift_hours"]
        prob += O[unit] >= rn_needed_hours - baseline_rn_hours, f"rn_cover_{unit}"

    planner_cost = float(capacity["planner_shift_cost"].mean())
    cost_terms.append(planner_cost * 2.0 * W)
    prob += pulp.lpSum(cost_terms)

    baseline_cost = baseline_daily_cost(capacity)
    # Soft budget: incremental daily operating cost excluding boarding penalty.
    operating = []
    for unit in units:
        row = cap.loc[unit]
        operating.append(float(row["flex_bed_open_cost"]) * (B[unit] - int(row["staffed_beds"])))
        operating.append(float(row["overflow_cost_per_day"]) * G[unit])
        operating.append(float(row["ot_hourly_cost"]) * O[unit])
    operating.append(planner_cost * 2.0 * W)
    prob += pulp.lpSum(operating) <= BUDGET_UPLIFT * baseline_cost, "budget"

    status = prob.solve(pulp.PULP_CBC_CMD(msg=int(solver_msg)))
    ok = pulp.LpStatus[status] == "Optimal"

    rows = []
    for unit in units:
        row = cap.loc[unit]
        b_val = int(round(pulp.value(B[unit]) or 0))
        g_val = int(round(pulp.value(G[unit]) or 0))
        o_val = float(pulp.value(O[unit]) or 0.0)
        u_val = float(pulp.value(U[unit]) or 0.0)
        rows.append(
            {
                "unit": unit,
                "baseline_staffed_beds": int(row["staffed_beds"]),
                "optimized_staffed_beds": b_val,
                "surge_beds_open": g_val,
                "overtime_hours": round(o_val, 2),
                "uncovered_peak": round(u_val, 3),
                "planning_demand": float(dem.loc[unit, "planning_demand"]),
                "licensed_beds": int(row["licensed_beds"]),
                "staffed_delta": b_val - int(row["staffed_beds"]),
                "status": pulp.LpStatus[status],
                "feasible": ok,
            }
        )
    plan = pd.DataFrame(rows)
    weekend_teams = int(round(pulp.value(W) or 0))
    summary = summarize_plan(plan, capacity, weekend_teams, float(pulp.value(prob.objective) or 0.0))
    summary["solver_status"] = pulp.LpStatus[status]
    summary["feasible"] = ok
    summary["planning_days"] = PLANNING_DAYS
    summary["weekend_teams"] = weekend_teams
    return plan, summary


def current_policy_cost(demand: pd.DataFrame, capacity: pd.DataFrame) -> dict:
    cap = capacity.set_index("unit")
    boarding_beds = 0.0
    overflow_beds = 0.0
    boarding_cost = 0.0
    overflow_cost = 0.0
    overtime_cost = 0.0
    overtime_hours = 0.0
    for rec in demand.itertuples(index=False):
        row = cap.loc[rec.unit]
        demand_u = float(rec.planning_demand)
        staffed = int(row["staffed_beds"])
        hard = int(row["licensed_beds"]) + int(row["surge_beds"])
        overflow = max(0.0, min(demand_u, hard) - staffed)
        board = max(0.0, demand_u - hard)
        overflow_beds += overflow
        boarding_beds += board
        overflow_cost += overflow * float(row["overflow_cost_per_day"])
        boarding_cost += board * float(row["boarding_cost_per_day"])
        rn_needed = 2.0 * 12.0 * demand_u / float(row["patients_per_rn"])
        baseline_rn = (row["weekday_rn_day"] + row["weekday_rn_night"]) * row["shift_hours"]
        ot = max(0.0, rn_needed - baseline_rn)
        overtime_hours += ot
        overtime_cost += ot * float(row["ot_hourly_cost"])
    incremental = boarding_cost + overflow_cost + overtime_cost
    return {
        "baseline_boarding_beds": round(float(boarding_beds), 3),
        "baseline_overflow_beds": round(float(overflow_beds), 3),
        "baseline_boarding_cost": round(float(boarding_cost), 2),
        "baseline_overflow_cost": round(float(overflow_cost), 2),
        "baseline_overtime_cost": round(float(overtime_cost), 2),
        "baseline_overtime_hours": round(float(overtime_hours), 2),
        "baseline_incremental_cost": round(float(incremental), 2),
        "baseline_daily_staffing_cost": round(float(baseline_daily_cost(capacity)), 2),
    }


def summarize_plan(
    plan: pd.DataFrame,
    capacity: pd.DataFrame,
    weekend_teams: int,
    objective: float,
) -> dict:
    cap = capacity.set_index("unit")
    staffing_cost = 0.0
    surge_cost = 0.0
    ot_cost = 0.0
    boarding_cost = 0.0
    for rec in plan.itertuples(index=False):
        row = cap.loc[rec.unit]
        extra = max(0, rec.optimized_staffed_beds - rec.baseline_staffed_beds)
        staffing_cost += extra * float(row["flex_bed_open_cost"])
        surge_cost += rec.surge_beds_open * float(row["overflow_cost_per_day"])
        ot_cost += rec.overtime_hours * float(row["ot_hourly_cost"])
        boarding_cost += rec.uncovered_peak * float(row["boarding_cost_per_day"]) * BOARDING_PENALTY_MULT
    planner = weekend_teams * 2.0 * float(capacity["planner_shift_cost"].mean())
    total = staffing_cost + surge_cost + ot_cost + boarding_cost + planner
    return {
        "objective_cost": round(objective, 2),
        "optimized_flex_bed_cost": round(staffing_cost, 2),
        "optimized_surge_cost": round(surge_cost, 2),
        "optimized_overtime_cost": round(ot_cost, 2),
        "optimized_boarding_cost": round(boarding_cost, 2),
        "optimized_weekend_team_cost": round(planner, 2),
        "optimized_daily_plan_cost": round(total, 2),
        "total_uncovered_peak": round(float(plan["uncovered_peak"].sum()), 3),
        "total_staffed_delta": int(plan["staffed_delta"].sum()),
        "total_surge_open": int(plan["surge_beds_open"].sum()),
        "total_overtime_hours": round(float(plan["overtime_hours"].sum()), 2),
    }


def savings_vs_baseline(base: dict, opt: dict) -> dict:
    baseline_cost = base["baseline_incremental_cost"]
    optimized_cost = opt["optimized_daily_plan_cost"]
    reduction = baseline_cost - optimized_cost
    pct = reduction / baseline_cost if baseline_cost else 0.0
    return {
        "baseline_window_cost": round(float(baseline_cost), 2),
        "optimized_window_cost": round(float(optimized_cost), 2),
        "window_cost_reduction": round(float(reduction), 2),
        "window_cost_reduction_pct": round(float(pct), 4),
        "boarding_beds_avoided": round(
            float(base["baseline_boarding_beds"] - opt["total_uncovered_peak"]), 3
        ),
    }


def save_plan(plan: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or STAFFING_PLAN_CSV
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plan.to_csv(path, index=False)
    return path
