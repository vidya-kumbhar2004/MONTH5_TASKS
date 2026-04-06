"""
src/inference/predictor.py
----------------------------
Unified prediction interface for both models.

  ChurnPredictor   — wraps churn model + preprocessor
  SalesPredictor   — wraps SalesForecaster

Both classes load artefacts once at startup and provide simple
dict-returning predict() methods used by the API layer.
"""

import logging
import pickle
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default artefact paths
CHURN_MODEL_PATH       = "artefacts/churn_model.pkl"
CHURN_PREPROCESSOR_PATH = "artefacts/churn_preprocessor.pkl"
SALES_FORECASTER_PATH  = "artefacts/sales_forecaster.pkl"


# ---------------------------------------------------------------------------
# Churn predictor
# ---------------------------------------------------------------------------

class ChurnPredictor:
    """
    Loads the fitted churn model and preprocessor and provides
    predict() for a single customer record.

    Input dict keys (matching customer_churn.csv columns)
    -------------------------------------------------------
    Tenure, MonthlyCharges, TotalCharges,
    Contract, PaymentMethod, PaperlessBilling, SeniorCitizen
    """

    def __init__(
        self,
        model_path: str = CHURN_MODEL_PATH,
        preprocessor_path: str = CHURN_PREPROCESSOR_PATH,
    ) -> None:
        with open(model_path, "rb") as f:
            self._model = pickle.load(f)
        with open(preprocessor_path, "rb") as f:
            self._preprocessor = pickle.load(f)
        logger.info("ChurnPredictor loaded.")

    def predict(self, customer: dict) -> dict:
        """
        Predict churn probability for one customer.

        Parameters
        ----------
        customer : dict with customer feature values

        Returns
        -------
        dict:
          prediction     : 'Churn' or 'No Churn'
          churn_probability : float (0–1)
          risk_level     : 'High' / 'Medium' / 'Low'
        """
        df  = pd.DataFrame([customer])
        X   = self._preprocessor.transform(df)
        prob = float(self._model.predict_proba(X)[0, 1])
        pred = "Churn" if prob >= 0.5 else "No Churn"

        # Risk tier based on probability
        if prob >= 0.70:
            risk = "High"
        elif prob >= 0.40:
            risk = "Medium"
        else:
            risk = "Low"

        return {
            "prediction":         pred,
            "churn_probability":  round(prob, 4),
            "risk_level":         risk,
            "input_summary": {
                "tenure_months":    customer.get("Tenure"),
                "monthly_charges":  customer.get("MonthlyCharges"),
                "contract_type":    customer.get("Contract"),
            },
        }

    def batch_predict(self, customers: list[dict]) -> list[dict]:
        """Predict churn for a list of customers."""
        return [self.predict(c) for c in customers]


# ---------------------------------------------------------------------------
# Sales predictor
# ---------------------------------------------------------------------------

class SalesPredictor:
    """
    Loads the fitted SalesForecaster and provides predict()
    for a given branch and number of forecast days.
    """

    def __init__(self, forecaster_path: str = SALES_FORECASTER_PATH) -> None:
        with open(forecaster_path, "rb") as f:
            self._forecaster = pickle.load(f)
        logger.info("SalesPredictor loaded.")

    def predict(self, branch: str, steps: int = 30) -> dict:
        """
        Forecast daily revenue for a branch.

        Parameters
        ----------
        branch : 'A', 'B', or 'C'
        steps  : number of future days (1–90)

        Returns
        -------
        dict:
          branch       : branch label
          steps        : number of days forecast
          forecast     : list of daily revenue predictions
          lower_ci     : 95% lower confidence interval
          upper_ci     : 95% upper confidence interval
          total_forecast : sum of forecasted revenue
        """
        df      = self._forecaster.predict(branch=branch, steps=steps)
        forecast = df["forecast"].tolist()
        lower   = df["lower_ci"].tolist()
        upper   = df["upper_ci"].tolist()

        return {
            "branch":          branch,
            "steps":           steps,
            "forecast":        forecast,
            "lower_ci":        lower,
            "upper_ci":        upper,
            "total_forecast":  round(sum(forecast), 2),
            "avg_daily":       round(sum(forecast) / steps, 2),
        }
