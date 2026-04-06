"""
src/models/sales_forecast_model.py
------------------------------------
Time series forecasting for supermarket_sales.csv.

Uses Ridge Regression with lag + rolling + calendar features (sklearn only —
no statsmodels required).  One model is fitted per branch (A, B, C).

Features
--------
  lag_1d, lag_7d, lag_14d      — revenue N days ago
  roll_mean_7d, roll_mean_14d  — rolling average
  day_of_week, month, is_weekend — calendar signals

Data facts
-----------
  Date range  : 2023-01-01 to 2023-12-31 (365 days)
  Avg daily revenue per branch : ~$1,700
  Branches    : A, B, C
"""

import logging
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

BRANCHES     = ["A", "B", "C"]
LAG_DAYS     = [1, 7, 14]
ROLLING_DAYS = [7, 14]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_ts_features(series: pd.Series) -> pd.DataFrame:
    """
    Build a regression feature matrix from a daily revenue Series.
    Rows with NaN (from lags / rolling) are dropped.
    """
    df = pd.DataFrame({"revenue": series.copy()})
    df.index = pd.to_datetime(df.index)

    for lag in LAG_DAYS:
        df[f"lag_{lag}d"] = df["revenue"].shift(lag)

    for window in ROLLING_DAYS:
        df[f"roll_mean_{window}d"] = df["revenue"].shift(1).rolling(window).mean()

    df["day_of_week"] = df.index.dayofweek
    df["month"]       = df.index.month
    df["is_weekend"]  = (df.index.dayofweek >= 5).astype(int)

    return df.dropna()


# ---------------------------------------------------------------------------
# Per-branch model
# ---------------------------------------------------------------------------

class BranchForecaster:
    """Ridge regression time series model for a single branch."""

    def __init__(self, branch: str) -> None:
        self.branch       = branch
        self._model       = Ridge(alpha=1.0)
        self._scaler      = StandardScaler()
        self._fitted      = False
        self._last_known  = None   # pd.Series — tail of training data
        self._residual_std = 0.0

    def fit(self, series: pd.Series) -> "BranchForecaster":
        self._last_known  = series.copy()
        features_df       = build_ts_features(series)
        X = features_df.drop(columns=["revenue"]).values
        y = features_df["revenue"].values

        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled, y)
        self._fitted = True

        train_pred          = self._model.predict(X_scaled)
        self._residual_std  = float(np.std(y - train_pred))
        rmse                = float(np.sqrt(mean_squared_error(y, train_pred)))
        logger.info("Branch %s fitted — train RMSE: $%.2f", self.branch, rmse)
        return self

    def predict(self, steps: int = 30) -> pd.DataFrame:
        """Recursive day-by-day forecast returning forecast + 95% CI."""
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")

        extended    = self._last_known.copy()
        predictions = []
        last_date   = extended.index[-1]
        std         = self._residual_std

        for step in range(steps):
            next_date = last_date + pd.Timedelta(days=step + 1)
            extended[next_date] = np.nan

            feat = build_ts_features(extended.ffill())
            if len(feat) == 0:
                break

            last_row = feat.iloc[[-1]].drop(columns=["revenue"])
            X_pred   = self._scaler.transform(last_row.values)
            pred_val = max(float(self._model.predict(X_pred)[0]), 0.0)

            extended[next_date] = pred_val
            predictions.append({
                "date":     next_date,
                "forecast": round(pred_val, 2),
                "lower_ci": round(max(pred_val - 1.96 * std, 0), 2),
                "upper_ci": round(pred_val + 1.96 * std, 2),
            })

        return pd.DataFrame(predictions).set_index("date")


# ---------------------------------------------------------------------------
# Multi-branch forecaster
# ---------------------------------------------------------------------------

class SalesForecaster:
    """Fits one BranchForecaster per branch and provides a unified interface."""

    def __init__(self) -> None:
        self._models: Dict[str, BranchForecaster] = {}
        self._fitted = False

    def fit(self, sales_df: pd.DataFrame) -> "SalesForecaster":
        from src.data_processing.sales_preprocessor import aggregate_daily_sales

        for branch in BRANCHES:
            daily            = aggregate_daily_sales(sales_df, branch=branch)
            self._models[branch] = BranchForecaster(branch).fit(daily)

        self._fitted = True
        logger.info("SalesForecaster fitted for all branches.")
        return self

    def predict(self, branch: str, steps: int = 30) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        if branch not in BRANCHES:
            raise ValueError(f"branch must be one of {BRANCHES}, got {branch!r}")
        return self._models[branch].predict(steps=steps)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("SalesForecaster saved to '%s'.", path)

    @classmethod
    def load(cls, path: str) -> "SalesForecaster":
        with open(path, "rb") as f:
            instance = pickle.load(f)
        logger.info("SalesForecaster loaded from '%s'.", path)
        return instance


# ---------------------------------------------------------------------------
# Holdout evaluation helper
# ---------------------------------------------------------------------------

def evaluate_forecast(series: pd.Series, branch: str, holdout_days: int = 30) -> dict:
    train = series.iloc[:-holdout_days]
    test  = series.iloc[-holdout_days:]

    bf    = BranchForecaster(branch).fit(train)
    preds = bf.predict(steps=holdout_days)

    y_pred = preds["forecast"].values
    y_true = test.values

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    mask = y_true > 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else 0.0

    return {"branch": branch, "rmse": round(rmse, 2), "mae": round(mae, 2), "mape_pct": round(mape, 2)}
