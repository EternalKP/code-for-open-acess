from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def make_estimator(name: str, n_unique_patients: int, seed: int):
    if name == "Ridge":
        return RidgeCV(alphas=np.logspace(-2, 4, 13), cv=5)
    if name == "MLP":
        return _make_mlp(10.0, n_unique_patients, seed)
    if name == "RF":
        return RandomForestRegressor(n_estimators=200, criterion="squared_error",
                                     max_features=0.5, min_samples_leaf=10,
                                     min_samples_split=20, bootstrap=True,
                                     n_jobs=1, random_state=seed)
    if name == "GBR":
        return GradientBoostingRegressor(
            loss="squared_error", learning_rate=0.05, n_estimators=200,
            subsample=0.8, criterion="friedman_mse", max_depth=2,
            min_samples_split=10, min_samples_leaf=5, max_features=None,
            random_state=seed)
    raise KeyError(name)


def _make_mlp(alpha: float, n_train: int, seed: int):
    hidden = (64, 32) if n_train >= 1000 else (32, 16)
    return MLPRegressor(
        hidden_layer_sizes=hidden, activation="relu", solver="adam",
        alpha=alpha, batch_size=min(64, n_train), learning_rate_init=5e-4,
        max_iter=350, shuffle=True, random_state=seed,
        tol=1e-4, early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=25, beta_1=0.9, beta_2=0.999, epsilon=1e-8)


def regression_metrics(y_true, y_pred) -> tuple[float, float, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1 - np.sum(err ** 2) / denom) if denom > 0 else float("nan")
    return rmse, mae, r2


def ordinal_metrics(y_true, y_pred, lo: int, hi: int) -> dict:
    yt = np.asarray(y_true, float)
    yp = np.clip(np.rint(np.asarray(y_pred, float)), lo, hi)
    diff = np.abs(yp - yt)
    return {"exact_accuracy": float(np.mean(diff == 0)),
            "adjacent_accuracy": float(np.mean(diff <= 1)),
            "mean_abs_grade_error": float(np.mean(diff)),
            "predicted_grade_min": int(yp.min()), "predicted_grade_max": int(yp.max())}


def calibration_metrics(y_true, y_pred) -> tuple[float, float]:
    x = np.asarray(y_pred, float)
    y = np.asarray(y_true, float)
    vx = np.var(x)
    if not np.isfinite(vx) or vx <= 1e-15:
        return float("nan"), float("nan")
    slope = float(np.cov(x, y, ddof=0)[0, 1] / vx)
    intercept = float(np.mean(y) - slope * np.mean(x))
    return intercept, slope


def quantile_scale_fit(matrix: np.ndarray):
    low = np.quantile(matrix, 0.005, axis=0)
    high = np.quantile(matrix, 0.995, axis=0)
    clipped = np.clip(matrix, low, high)
    mean = clipped.mean(axis=0)
    std = clipped.std(axis=0, ddof=0)
    std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
    return dict(low=low, high=high, mean=mean, std=std)


def quantile_scale_apply(matrix: np.ndarray, params: dict) -> np.ndarray:
    clipped = np.clip(matrix, params["low"], params["high"])
    return ((clipped - params["mean"]) / params["std"]).astype(np.float64)
