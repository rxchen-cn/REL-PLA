from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import spearmanr


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.sqrt(((y - f) ** 2).mean(axis=0)))


def mae(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(y - f).mean())


def sd(y: np.ndarray, f: np.ndarray) -> float:
    y = y.reshape(-1, 1)
    f = f.reshape(-1, 1)
    if len(y) <= 1:
        return 0.0

    design = np.concatenate([f, np.ones_like(f)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    y_ = design @ coef
    return float(np.sqrt(((y - y_) ** 2).sum() / (len(y) - 1)))


def pearson(y: np.ndarray, f: np.ndarray) -> float:
    if len(y) <= 1:
        return 0.0
    return float(np.corrcoef(y, f)[0, 1])


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if y_true.size == 0:
        return {
            "rmse": float("inf"),
            "mae": float("inf"),
            "sd": float("inf"),
            "pearson": 0.0,
            "spearman": 0.0,
            "num_samples": 0,
        }

    rmse_value = rmse(y_true, y_pred)
    mae_value = mae(y_true, y_pred)
    sd_value = sd(y_true, y_pred)
    pearson_value = pearson(y_true, y_pred)
    if y_true.size > 1:
        spearman_value = float(spearmanr(y_true, y_pred)[0])
    else:
        spearman_value = 0.0

    return {
        "rmse": rmse_value,
        "mae": mae_value,
        "sd": sd_value,
        "pearson": pearson_value,
        "spearman": spearman_value,
        "num_samples": int(y_true.size),
    }
