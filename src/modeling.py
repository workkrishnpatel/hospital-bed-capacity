"""
Length of stay and occupancy forecasting models.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import LOS_MODEL_PATH, OCC_MODEL_PATH, SEED
from src.metrics import metrics_by_model, regression_metrics
from src.preprocessing import LOS_CATEGORICAL, LOS_NUMERIC, OCC_CATEGORICAL, OCC_NUMERIC


def _encoder():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", _encoder(), categorical),
        ]
    )


def _fit_predict(model, train, test, numeric, categorical, target: str):
    pipe = Pipeline(
        steps=[
            ("prep", make_preprocessor(numeric, categorical)),
            ("model", model),
        ]
    )
    X_train = train[numeric + categorical]
    X_test = test[numeric + categorical]
    pipe.fit(X_train, train[target])
    pred = pipe.predict(X_test)
    return pipe, pred


def run_los_models(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict, object]:
    models = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=180,
            max_depth=10,
            min_samples_leaf=8,
            random_state=SEED,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=180,
            max_depth=3,
            learning_rate=0.06,
            random_state=SEED,
        ),
    }
    rows = []
    fitted = {}
    naive_pred = np.full(len(test), float(train["los_days"].mean()))
    for i, (_, rec) in enumerate(test.iterrows()):
        rows.append(
            {
                "encounter_id": rec["encounter_id"],
                "unit": rec["unit"],
                "admit_date": rec["admit_date"],
                "y_true": float(rec["los_days"]),
                "y_pred": float(naive_pred[i]),
                "model": "mean_baseline",
            }
        )
    for name, model in models.items():
        pipe, pred = _fit_predict(
            model, train, test, LOS_NUMERIC, LOS_CATEGORICAL, "los_days"
        )
        fitted[name] = pipe
        for rec, yhat in zip(test.itertuples(index=False), pred):
            rows.append(
                {
                    "encounter_id": rec.encounter_id,
                    "unit": rec.unit,
                    "admit_date": rec.admit_date,
                    "y_true": float(rec.los_days),
                    "y_pred": float(yhat),
                    "model": name,
                }
            )
    pred_df = pd.DataFrame(rows)
    metrics = metrics_by_model(pred_df)
    best = min(
        (m for m in metrics if m != "mean_baseline"),
        key=lambda m: metrics[m]["mae"],
    )
    joblib.dump(fitted[best], LOS_MODEL_PATH)
    return pred_df, {"by_model": metrics, "best_model": best}, fitted[best]


def run_occupancy_models(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, dict, object]:
    models = {
        "ridge": Ridge(alpha=1.0),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=4,
            random_state=SEED,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=220,
            max_depth=3,
            learning_rate=0.06,
            random_state=SEED,
        ),
    }
    rows = []
    fitted = {}
    for rec in test.itertuples(index=False):
        rows.append(
            {
                "date": rec.date,
                "unit": rec.unit,
                "y_true": float(rec.midnight_census),
                "y_pred": float(rec.census_lag7),
                "model": "seasonal_naive",
            }
        )
        rows.append(
            {
                "date": rec.date,
                "unit": rec.unit,
                "y_true": float(rec.midnight_census),
                "y_pred": float(rec.census_lag1),
                "model": "persist_lag1",
            }
        )
    for name, model in models.items():
        pipe, pred = _fit_predict(
            model, train, test, OCC_NUMERIC, OCC_CATEGORICAL, "midnight_census"
        )
        fitted[name] = pipe
        for rec, yhat in zip(test.itertuples(index=False), pred):
            rows.append(
                {
                    "date": rec.date,
                    "unit": rec.unit,
                    "y_true": float(rec.midnight_census),
                    "y_pred": float(max(yhat, 0.0)),
                    "model": name,
                }
            )
    pred_df = pd.DataFrame(rows)
    metrics = metrics_by_model(pred_df)
    best = min(
        (m for m in metrics if m not in ("seasonal_naive", "persist_lag1")),
        key=lambda m: metrics[m]["mae"],
    )
    joblib.dump(fitted[best], OCC_MODEL_PATH)
    return pred_df, {"by_model": metrics, "best_model": best}, fitted[best]


def occupancy_forecast_window(
    occ_features: pd.DataFrame,
    model,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    window = occ_features[(occ_features["date"] >= start) & (occ_features["date"] <= end)].copy()
    X = window[OCC_NUMERIC + OCC_CATEGORICAL]
    window["forecast_census"] = np.clip(model.predict(X), 0, None)
    return window


def los_holdout_summary(pred_df: pd.DataFrame, model: str) -> dict:
    grp = pred_df[pred_df["model"] == model]
    return regression_metrics(grp["y_true"], grp["y_pred"])
