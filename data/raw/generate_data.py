#!/usr/bin/env python3
"""
Synthetic hospital operations generator.

Author: Krishn Patel
Program: M.Sc. Mathematics, 2025 to 2027
Affiliation: Department of Mathematics, IIT Bombay

Creates three CSVs with a fixed random seed. No real patient identifiers.

  1. admissions_discharges.csv
  2. unit_capacity_staffing.csv
  3. daily_unit_operations.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
RNG = np.random.default_rng(SEED)
RAW_DIR = Path(__file__).resolve().parent

START = pd.Timestamp("2024-07-01")
END = pd.Timestamp("2025-12-31")

UNITS = [
    {
        "unit": "ICU",
        "licensed_beds": 24,
        "staffed_beds": 22,
        "surge_beds": 2,
        "target_occupancy": 0.80,
        "patients_per_rn": 2.0,
        "weekday_rn_day": 12,
        "weekday_rn_night": 11,
        "weekend_rn_day": 11,
        "weekend_rn_night": 11,
        "rn_hourly_cost": 78.0,
        "ot_hourly_cost": 117.0,
        "base_daily_admits": 2.72,
        "base_los": 4.4,
        "boarding_cost_per_day": 2400.0,
        "overflow_cost_per_day": 980.0,
        "flu_admit_mult": 1.18,
        "flu_los_mult": 1.12,
    },
    {
        "unit": "Stepdown",
        "licensed_beds": 30,
        "staffed_beds": 28,
        "surge_beds": 3,
        "target_occupancy": 0.85,
        "patients_per_rn": 3.0,
        "weekday_rn_day": 10,
        "weekday_rn_night": 9,
        "weekend_rn_day": 9,
        "weekend_rn_night": 8,
        "rn_hourly_cost": 68.0,
        "ot_hourly_cost": 102.0,
        "base_daily_admits": 4.72,
        "base_los": 3.5,
        "boarding_cost_per_day": 1850.0,
        "overflow_cost_per_day": 860.0,
        "flu_admit_mult": 1.12,
        "flu_los_mult": 1.08,
    },
    {
        "unit": "Telemetry",
        "licensed_beds": 48,
        "staffed_beds": 44,
        "surge_beds": 4,
        "target_occupancy": 0.88,
        "patients_per_rn": 4.0,
        "weekday_rn_day": 12,
        "weekday_rn_night": 11,
        "weekend_rn_day": 10,
        "weekend_rn_night": 10,
        "rn_hourly_cost": 64.0,
        "ot_hourly_cost": 96.0,
        "base_daily_admits": 6.95,
        "base_los": 3.9,
        "boarding_cost_per_day": 1720.0,
        "overflow_cost_per_day": 820.0,
        "flu_admit_mult": 1.16,
        "flu_los_mult": 1.10,
    },
    {
        "unit": "MedSurg",
        "licensed_beds": 84,
        "staffed_beds": 76,
        "surge_beds": 8,
        "target_occupancy": 0.90,
        "patients_per_rn": 5.5,
        "weekday_rn_day": 15,
        "weekday_rn_night": 13,
        "weekend_rn_day": 13,
        "weekend_rn_night": 12,
        "rn_hourly_cost": 58.0,
        "ot_hourly_cost": 87.0,
        "base_daily_admits": 11.70,
        "base_los": 4.2,
        "boarding_cost_per_day": 1600.0,
        "overflow_cost_per_day": 740.0,
        "flu_admit_mult": 1.14,
        "flu_los_mult": 1.10,
    },
    {
        "unit": "Surgical",
        "licensed_beds": 36,
        "staffed_beds": 32,
        "surge_beds": 3,
        "target_occupancy": 0.85,
        "patients_per_rn": 4.5,
        "weekday_rn_day": 8,
        "weekday_rn_night": 7,
        "weekend_rn_day": 6,
        "weekend_rn_night": 6,
        "rn_hourly_cost": 62.0,
        "ot_hourly_cost": 93.0,
        "base_daily_admits": 6.35,
        "base_los": 3.1,
        "boarding_cost_per_day": 1680.0,
        "overflow_cost_per_day": 780.0,
        "flu_admit_mult": 1.08,
        "flu_los_mult": 1.06,
    },
]

AGE_BANDS = ["18 to 39", "40 to 64", "65 to 79", "80 plus"]
AGE_PROBS = [0.16, 0.34, 0.32, 0.18]
SOURCES = ["Emergency", "Elective", "Transfer"]
WEEKDAY_ADMIT = {
    0: 1.12,
    1: 1.10,
    2: 1.06,
    3: 1.04,
    4: 0.98,
    5: 0.78,
    6: 0.74,
}
WEEKDAY_ELECTIVE = {
    0: 1.25,
    1: 1.22,
    2: 1.18,
    3: 1.12,
    4: 0.92,
    5: 0.28,
    6: 0.18,
}


def is_flu_season(day: pd.Timestamp) -> int:
    month = int(day.month)
    return int(month in (12, 1, 2))


def sample_source(unit: str, weekday: int) -> str:
    if unit == "Surgical":
        probs = np.array([0.22, 0.70, 0.08])
    elif unit == "ICU":
        probs = np.array([0.62, 0.08, 0.30])
    else:
        probs = np.array([0.58, 0.27, 0.15])
    if weekday >= 5:
        probs = probs * np.array([1.25, 0.35, 1.05])
        probs = probs / probs.sum()
    return str(RNG.choice(SOURCES, p=probs))


def sample_acuity(unit: str, flu: int, age_band: str) -> int:
    if unit == "ICU":
        base = np.array([0.00, 0.04, 0.18, 0.42, 0.36])
    elif unit == "Stepdown":
        base = np.array([0.02, 0.12, 0.38, 0.36, 0.12])
    elif unit == "Telemetry":
        base = np.array([0.06, 0.24, 0.40, 0.24, 0.06])
    elif unit == "Surgical":
        base = np.array([0.10, 0.32, 0.38, 0.16, 0.04])
    else:
        base = np.array([0.12, 0.34, 0.34, 0.16, 0.04])
    if flu:
        base = base * np.array([0.75, 0.90, 1.05, 1.20, 1.30])
    if age_band in ("65 to 79", "80 plus"):
        base = base * np.array([0.70, 0.88, 1.05, 1.18, 1.25])
    base = np.clip(base, 1e-6, None)
    base = base / base.sum()
    return int(RNG.choice([1, 2, 3, 4, 5], p=base))


def clinical_los(unit_row: dict, acuity: int, flu: int, age_band: str, source: str) -> float:
    mean = float(unit_row["base_los"])
    mean *= 0.72 + 0.14 * acuity
    if flu:
        mean *= float(unit_row["flu_los_mult"])
    if age_band == "80 plus":
        mean *= 1.16
    elif age_band == "65 to 79":
        mean *= 1.08
    if source == "Elective":
        mean *= 0.86
    elif source == "Transfer":
        mean *= 1.10
    sigma = 0.38
    mu = np.log(max(mean, 0.6)) - 0.5 * sigma * sigma
    los = float(RNG.lognormal(mu, sigma))
    return float(np.clip(los, 1.0, 21.0))


def delay_days(unit: str, weekday_ready: int, flu: int, acuity: int, source: str) -> float:
    p = 0.09
    if weekday_ready >= 4:
        p += 0.08
    if flu:
        p += 0.06
    if acuity >= 4:
        p += 0.05
    if unit in ("ICU", "MedSurg"):
        p += 0.04
    if source == "Emergency":
        p += 0.03
    if RNG.random() > p:
        return 0.0
    extra = float(RNG.gamma(1.6, 0.85))
    if weekday_ready >= 4:
        extra += float(RNG.uniform(0.4, 1.4))
    return float(np.clip(extra, 0.4, 6.5))


def weekend_hold(discharge_weekday: int) -> int:
    if discharge_weekday == 5 and RNG.random() < 0.34:
        return 2
    if discharge_weekday == 6 and RNG.random() < 0.38:
        return 1
    if discharge_weekday == 4 and RNG.random() < 0.12:
        return 3
    return 0


def build_capacity_table() -> pd.DataFrame:
    rows = []
    for u in UNITS:
        rows.append(
            {
                "unit": u["unit"],
                "licensed_beds": u["licensed_beds"],
                "staffed_beds": u["staffed_beds"],
                "surge_beds": u["surge_beds"],
                "target_occupancy": u["target_occupancy"],
                "patients_per_rn": u["patients_per_rn"],
                "weekday_rn_day": u["weekday_rn_day"],
                "weekday_rn_night": u["weekday_rn_night"],
                "weekend_rn_day": u["weekend_rn_day"],
                "weekend_rn_night": u["weekend_rn_night"],
                "rn_hourly_cost": u["rn_hourly_cost"],
                "ot_hourly_cost": u["ot_hourly_cost"],
                "shift_hours": 12,
                "discharge_planner_fte": 1.4 if u["unit"] != "Surgical" else 0.8,
                "boarding_cost_per_day": u["boarding_cost_per_day"],
                "overflow_cost_per_day": u["overflow_cost_per_day"],
                "planner_shift_cost": 420.0,
                "flex_bed_open_cost": 310.0,
            }
        )
    return pd.DataFrame(rows)


def simulate() -> tuple[pd.DataFrame, pd.DataFrame]:
    unit_map = {u["unit"]: u for u in UNITS}
    dates = pd.date_range(START, END, freq="D")
    in_house: dict[str, list[dict]] = {u["unit"]: [] for u in UNITS}
    boarding_queue: dict[str, list[dict]] = {u["unit"]: [] for u in UNITS}
    encounters: list[dict] = []
    daily_rows: list[dict] = []
    next_id = 1

    # Warm start census near target occupancy so July is not empty.
    for u in UNITS:
        n0 = int(round(u["staffed_beds"] * u["target_occupancy"] * 0.92))
        for _ in range(n0):
            age = str(RNG.choice(AGE_BANDS, p=AGE_PROBS))
            acuity = sample_acuity(u["unit"], 0, age)
            source = sample_source(u["unit"], 1)
            los = clinical_los(u, acuity, 0, age, source)
            remaining = max(1, int(round(los * float(RNG.uniform(0.15, 0.85)))))
            admit = START - pd.Timedelta(days=int(round(los - remaining + 1)))
            rec = {
                "encounter_id": f"E{next_id:06d}",
                "unit": u["unit"],
                "acuity": acuity,
                "age_band": age,
                "admission_source": source,
                "admit_date": admit,
                "bed_date": admit,
                "admit_weekday": int(admit.dayofweek),
                "flu_season": is_flu_season(admit),
                "clinical_los_days": round(los, 2),
                "delay_days": 0.0,
                "weekend_hold_days": 0,
                "boarding_days": 0.0,
                "remaining": remaining,
                "ready": False,
            }
            next_id += 1
            in_house[u["unit"]].append(rec)

    for day in dates:
        flu = is_flu_season(day)
        weekday = int(day.dayofweek)
        weekend = int(weekday >= 5)

        for u in UNITS:
            unit = u["unit"]
            stay = in_house[unit]
            still = []
            discharges_today = 0
            delayed_discharges = 0
            for p in stay:
                p["remaining"] -= 1
                if p["remaining"] > 0:
                    still.append(p)
                    continue
                hold = weekend_hold(weekday)
                if hold > 0:
                    p["weekend_hold_days"] = int(p.get("weekend_hold_days", 0) + hold)
                    p["remaining"] = hold
                    still.append(p)
                    continue
                discharges_today += 1
                delay = float(p.get("delay_days", 0.0))
                if delay > 0:
                    delayed_discharges += 1
                discharge_date = day
                bed_date = pd.Timestamp(p.get("bed_date", p["admit_date"]))
                los_days = (discharge_date - bed_date).days
                los_days = max(float(los_days), 1.0)
                encounters.append(
                    {
                        "encounter_id": p["encounter_id"],
                        "unit": unit,
                        "admit_date": pd.Timestamp(p["admit_date"]).strftime("%Y-%m-%d"),
                        "bed_date": bed_date.strftime("%Y-%m-%d"),
                        "discharge_date": discharge_date.strftime("%Y-%m-%d"),
                        "los_days": round(float(los_days), 2),
                        "clinical_los_days": p["clinical_los_days"],
                        "delay_days": round(delay, 2),
                        "weekend_hold_days": int(p.get("weekend_hold_days", 0)),
                        "boarding_days": round(float(p.get("boarding_days", 0.0)), 2),
                        "acuity": p["acuity"],
                        "age_band": p["age_band"],
                        "admission_source": p["admission_source"],
                        "admit_weekday": p["admit_weekday"],
                        "admit_weekday_name": pd.Timestamp(p["admit_date"]).day_name(),
                        "discharge_weekday": weekday,
                        "flu_season": p["flu_season"],
                        "delayed_discharge_flag": int(delay > 0),
                    }
                )
            in_house[unit] = still

            staffed = int(u["staffed_beds"])
            licensed = int(u["licensed_beds"])
            surge_cap = int(u["surge_beds"])
            hard_cap = licensed + surge_cap
            emergency_cap = hard_cap + 2

            # Admit boarding queue first.
            queue = boarding_queue[unit]
            admitted_from_board = []
            remain_queue = []
            for b in queue:
                waited = float(b.get("boarding_days", 0.0) + 1.0)
                can_place = len(in_house[unit]) < hard_cap or (
                    waited >= 1.25 and len(in_house[unit]) < emergency_cap
                )
                if can_place:
                    b["boarding_days"] = waited
                    b["bed_date"] = day
                    b["remaining"] = max(1, int(round(b["clinical_los_days"] + b["delay_days"])))
                    in_house[unit].append(b)
                    admitted_from_board.append(b)
                else:
                    b["boarding_days"] = waited
                    remain_queue.append(b)
            boarding_queue[unit] = remain_queue

            lam = float(u["base_daily_admits"]) * WEEKDAY_ADMIT[weekday]
            if flu:
                lam *= float(u["flu_admit_mult"])
            if unit == "Surgical":
                lam *= WEEKDAY_ELECTIVE[weekday] / WEEKDAY_ADMIT[weekday]
            n_arrivals = int(RNG.poisson(lam))
            admits_today = 0
            boarded_today = 0
            boarding_hours_today = 0.0
            for _ in range(n_arrivals):
                age = str(RNG.choice(AGE_BANDS, p=AGE_PROBS))
                source = sample_source(unit, weekday)
                acuity = sample_acuity(unit, flu, age)
                los = clinical_los(u, acuity, flu, age, source)
                ready_wd = int((day + pd.Timedelta(days=int(round(los)))).dayofweek)
                delay = delay_days(unit, ready_wd, flu, acuity, source)
                rec = {
                    "encounter_id": f"E{next_id:06d}",
                    "unit": unit,
                    "acuity": acuity,
                    "age_band": age,
                    "admission_source": source,
                    "admit_date": day,
                    "bed_date": day,
                    "admit_weekday": weekday,
                    "flu_season": flu,
                    "clinical_los_days": round(los, 2),
                    "delay_days": delay,
                    "weekend_hold_days": 0,
                    "boarding_days": 0.0,
                    "remaining": max(1, int(round(los + delay))),
                    "ready": False,
                }
                next_id += 1
                if len(in_house[unit]) < hard_cap:
                    in_house[unit].append(rec)
                    admits_today += 1
                else:
                    rec["boarding_days"] = 0.35
                    boarding_queue[unit].append(rec)
                    boarded_today += 1
                    boarding_hours_today += 8.4

            census = len(in_house[unit])
            overflow_beds = max(0, census - staffed)
            surge_used = min(overflow_beds, licensed + surge_cap - staffed)
            boarding_census = len(boarding_queue[unit])
            boarding_hours_today += boarding_census * 18.0
            boarding_days = boarding_hours_today / 24.0
            occ_staffed = census / staffed if staffed else 0.0
            occ_licensed = census / licensed if licensed else 0.0
            rn_day = u["weekend_rn_day"] if weekend else u["weekday_rn_day"]
            rn_night = u["weekend_rn_night"] if weekend else u["weekday_rn_night"]
            rn_hours = (rn_day + rn_night) * 12
            needed_rn = census / float(u["patients_per_rn"])
            staffed_rn = rn_day + rn_night
            rn_gap = max(0.0, needed_rn * 2 - staffed_rn)
            ot_hours = rn_gap * 12
            boarding_cost = boarding_days * float(u["boarding_cost_per_day"])
            overflow_cost = surge_used * float(u["overflow_cost_per_day"])
            ot_cost = ot_hours * float(u["ot_hourly_cost"])
            daily_rows.append(
                {
                    "date": day.strftime("%Y-%m-%d"),
                    "unit": unit,
                    "weekday": weekday,
                    "weekday_name": day.day_name(),
                    "flu_season": flu,
                    "weekend_flag": weekend,
                    "admits": admits_today + len(admitted_from_board),
                    "discharges": discharges_today,
                    "delayed_discharges": delayed_discharges,
                    "midnight_census": census,
                    "staffed_beds": staffed,
                    "licensed_beds": licensed,
                    "occupancy_staffed": round(occ_staffed, 4),
                    "occupancy_licensed": round(occ_licensed, 4),
                    "overflow_beds": int(overflow_beds),
                    "surge_beds_used": int(surge_used),
                    "boarding_patients": int(boarding_census),
                    "boarding_hours": round(boarding_hours_today, 2),
                    "boarding_days": round(boarding_days, 3),
                    "rn_hours": rn_hours,
                    "overtime_hours": round(ot_hours, 2),
                    "boarding_cost": round(boarding_cost, 2),
                    "overflow_cost": round(overflow_cost, 2),
                    "overtime_cost": round(ot_cost, 2),
                    "total_congestion_cost": round(boarding_cost + overflow_cost + ot_cost, 2),
                }
            )

    # Close remaining in house stays on the day after END so LOS is complete.
    close_day = END + pd.Timedelta(days=1)
    for u in UNITS:
        unit = u["unit"]
        leftover = in_house[unit] + boarding_queue[unit]
        for p in leftover:
            encounters.append(
                {
                    "encounter_id": p["encounter_id"],
                    "unit": unit,
                    "admit_date": pd.Timestamp(p["admit_date"]).strftime("%Y-%m-%d"),
                    "bed_date": pd.Timestamp(p.get("bed_date", p["admit_date"])).strftime("%Y-%m-%d"),
                    "discharge_date": close_day.strftime("%Y-%m-%d"),
                    "los_days": round(
                        max((close_day - pd.Timestamp(p.get("bed_date", p["admit_date"]))).days, 1),
                        2,
                    ),
                    "clinical_los_days": p["clinical_los_days"],
                    "delay_days": round(float(p.get("delay_days", 0.0)), 2),
                    "weekend_hold_days": int(p.get("weekend_hold_days", 0)),
                    "boarding_days": round(float(p.get("boarding_days", 0.0)), 2),
                    "acuity": p["acuity"],
                    "age_band": p["age_band"],
                    "admission_source": p["admission_source"],
                    "admit_weekday": p["admit_weekday"],
                    "admit_weekday_name": pd.Timestamp(p["admit_date"]).day_name(),
                    "discharge_weekday": int(close_day.dayofweek),
                    "flu_season": p["flu_season"],
                    "delayed_discharge_flag": int(float(p.get("delay_days", 0.0)) > 0),
                    "censored_flag": 1,
                }
            )

    enc = pd.DataFrame(encounters)
    if "censored_flag" not in enc.columns:
        enc["censored_flag"] = 0
    enc["censored_flag"] = enc["censored_flag"].fillna(0).astype(int)
    daily = pd.DataFrame(daily_rows)
    return enc, daily


def main() -> None:
    capacity = build_capacity_table()
    encounters, daily = simulate()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    encounters.to_csv(RAW_DIR / "admissions_discharges.csv", index=False)
    capacity.to_csv(RAW_DIR / "unit_capacity_staffing.csv", index=False)
    daily.to_csv(RAW_DIR / "daily_unit_operations.csv", index=False)
    print(f"encounters={len(encounters)} daily_rows={len(daily)} units={capacity['unit'].nunique()}")
    print(encounters.groupby("unit")["los_days"].mean().round(2).to_string())
    print("mean occupancy_staffed", round(daily["occupancy_staffed"].mean(), 3))
    print("boarding_cost", round(daily["boarding_cost"].sum(), 0))
    print("share delayed", round(encounters["delayed_discharge_flag"].mean(), 3))


if __name__ == "__main__":
    main()
