"""
Forecast error metrics.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import METRICS_PATH


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = np.clip(np.abs(y_true), 1e-6, None)
    mape = float(np.mean(np.abs(err) / denom) * 100.0)
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4),
    }


def metrics_by_model(pred_df: pd.DataFrame, model_col: str = "model") -> dict:
    out = {}
    for model, grp in pred_df.groupby(model_col):
        out[str(model)] = regression_metrics(grp["y_true"], grp["y_pred"])
    return out


def save_metrics(metrics: dict, path: Path | None = None) -> Path:
    path = path or METRICS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return path
