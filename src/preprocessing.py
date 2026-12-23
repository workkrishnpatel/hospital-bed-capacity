"""
Load synthetic hospital extracts and build modeling tables.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    ADMISSIONS_CSV,
    CAPACITY_CSV,
    ENCOUNTER_FEATURES_CSV,
    HOLDOUT_DAYS,
    LOS_TEST_CSV,
    LOS_TRAIN_CSV,
    OCC_TEST_CSV,
    OCC_TRAIN_CSV,
    OCCUPANCY_FEATURES_CSV,
    OPERATIONS_CSV,
    PROCESSED_DIR,
    UNIT_BOTTLENECK_CSV,
)


LOS_NUMERIC = ["acuity", "admit_weekday", "flu_season"]
LOS_CATEGORICAL = ["unit", "age_band", "admission_source"]
OCC_NUMERIC = [
    "census_lag1",
    "census_lag7",
    "admits_lag1",
    "discharges_lag1",
    "occupancy_lag1",
    "weekday",
    "weekend_flag",
    "flu_season",
    "month",
]
OCC_CATEGORICAL = ["unit"]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    admissions = pd.read_csv(ADMISSIONS_CSV, parse_dates=["admit_date", "discharge_date", "bed_date"])
    capacity = pd.read_csv(CAPACITY_CSV)
    operations = pd.read_csv(OPERATIONS_CSV, parse_dates=["date"])
    return admissions, capacity, operations


def build_encounter_features(admissions: pd.DataFrame) -> pd.DataFrame:
    df = admissions.copy()
    df = df[df["censored_flag"] == 0].copy()
    df["weekend_admit"] = (df["admit_weekday"] >= 5).astype(int)
    df["high_acuity"] = (df["acuity"] >= 4).astype(int)
    df["los_days"] = df["los_days"].astype(float)
    return df


def build_occupancy_features(operations: pd.DataFrame) -> pd.DataFrame:
    df = operations.sort_values(["unit", "date"]).copy()
    df["month"] = df["date"].dt.month
    grouped = df.groupby("unit", group_keys=False)
    df["census_lag1"] = grouped["midnight_census"].shift(1)
    df["census_lag7"] = grouped["midnight_census"].shift(7)
    df["admits_lag1"] = grouped["admits"].shift(1)
    df["discharges_lag1"] = grouped["discharges"].shift(1)
    df["occupancy_lag1"] = grouped["occupancy_staffed"].shift(1)
    df = df.dropna(subset=["census_lag1", "census_lag7"]).reset_index(drop=True)
    return df


def chronological_split(df: pd.DataFrame, date_col: str, holdout_days: int = HOLDOUT_DAYS):
    max_date = df[date_col].max()
    cutoff = max_date - pd.Timedelta(days=holdout_days - 1)
    train = df[df[date_col] < cutoff].copy()
    test = df[df[date_col] >= cutoff].copy()
    return train, test, cutoff


def unit_bottleneck_table(operations: pd.DataFrame, capacity: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for unit, grp in operations.groupby("unit"):
        cap = capacity.loc[capacity["unit"] == unit].iloc[0]
        rows.append(
            {
                "unit": unit,
                "staffed_beds": int(cap["staffed_beds"]),
                "licensed_beds": int(cap["licensed_beds"]),
                "mean_occupancy": round(float(grp["occupancy_staffed"].mean()), 4),
                "p90_occupancy": round(float(grp["occupancy_staffed"].quantile(0.90)), 4),
                "share_days_over_95": round(float((grp["occupancy_staffed"] > 0.95).mean()), 4),
                "share_days_over_100": round(float((grp["occupancy_staffed"] > 1.00).mean()), 4),
                "mean_overflow_beds": round(float(grp["overflow_beds"].mean()), 3),
                "boarding_hours": round(float(grp["boarding_hours"].sum()), 2),
                "boarding_cost": round(float(grp["boarding_cost"].sum()), 2),
                "overflow_cost": round(float(grp["overflow_cost"].sum()), 2),
                "overtime_cost": round(float(grp["overtime_cost"].sum()), 2),
                "congestion_cost": round(float(grp["total_congestion_cost"].sum()), 2),
                "flu_mean_occupancy": round(
                    float(grp.loc[grp["flu_season"] == 1, "occupancy_staffed"].mean()), 4
                ),
                "nonflu_mean_occupancy": round(
                    float(grp.loc[grp["flu_season"] == 0, "occupancy_staffed"].mean()), 4
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["bottleneck_score"] = (
        0.35 * out["mean_occupancy"]
        + 0.25 * out["share_days_over_95"]
        + 0.20 * (out["boarding_cost"] / out["boarding_cost"].max())
        + 0.20 * (out["congestion_cost"] / out["congestion_cost"].max())
    ).round(4)
    return out.sort_values("bottleneck_score", ascending=False).reset_index(drop=True)


def build_processed_dataset() -> dict:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    admissions, capacity, operations = load_raw()
    encounters = build_encounter_features(admissions)
    occupancy = build_occupancy_features(operations)
    los_train, los_test, los_cutoff = chronological_split(encounters, "admit_date")
    occ_train, occ_test, occ_cutoff = chronological_split(occupancy, "date")
    bottlenecks = unit_bottleneck_table(operations, capacity)

    encounters.to_csv(ENCOUNTER_FEATURES_CSV, index=False)
    occupancy.to_csv(OCCUPANCY_FEATURES_CSV, index=False)
    los_train.to_csv(LOS_TRAIN_CSV, index=False)
    los_test.to_csv(LOS_TEST_CSV, index=False)
    occ_train.to_csv(OCC_TRAIN_CSV, index=False)
    occ_test.to_csv(OCC_TEST_CSV, index=False)
    bottlenecks.to_csv(UNIT_BOTTLENECK_CSV, index=False)

    return {
        "admissions": admissions,
        "capacity": capacity,
        "operations": operations,
        "encounters": encounters,
        "occupancy": occupancy,
        "los_train": los_train,
        "los_test": los_test,
        "occ_train": occ_train,
        "occ_test": occ_test,
        "bottlenecks": bottlenecks,
        "los_cutoff": str(los_cutoff.date()),
        "occ_cutoff": str(occ_cutoff.date()),
    }
