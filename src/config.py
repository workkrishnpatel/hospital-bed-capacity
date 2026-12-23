"""
Project wide configuration and fixed seed.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from pathlib import Path

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
RESUME_PATH = OUTPUTS_DIR / "resume_pointers.json"

ADMISSIONS_CSV = RAW_DIR / "admissions_discharges.csv"
CAPACITY_CSV = RAW_DIR / "unit_capacity_staffing.csv"
OPERATIONS_CSV = RAW_DIR / "daily_unit_operations.csv"

ENCOUNTER_FEATURES_CSV = PROCESSED_DIR / "encounter_features.csv"
OCCUPANCY_FEATURES_CSV = PROCESSED_DIR / "occupancy_features.csv"
LOS_TRAIN_CSV = PROCESSED_DIR / "los_train.csv"
LOS_TEST_CSV = PROCESSED_DIR / "los_test.csv"
OCC_TRAIN_CSV = PROCESSED_DIR / "occupancy_train.csv"
OCC_TEST_CSV = PROCESSED_DIR / "occupancy_test.csv"
UNIT_BOTTLENECK_CSV = PROCESSED_DIR / "unit_bottleneck.csv"
STAFFING_PLAN_CSV = OUTPUTS_DIR / "staffing_capacity_plan.csv"
OCC_FORECAST_CSV = OUTPUTS_DIR / "occupancy_forecast.csv"
LOS_PREDICTIONS_CSV = OUTPUTS_DIR / "los_predictions.csv"

HOLDOUT_DAYS = 90
PLANNING_DAYS = 14
TARGET_OCCUPANCY = 0.85
WEEKEND_DISCHARGE_LIFT = 0.35
LOS_MODEL_PATH = OUTPUTS_DIR / "los_gradient_boosting.joblib"
OCC_MODEL_PATH = OUTPUTS_DIR / "occupancy_gradient_boosting.joblib"
