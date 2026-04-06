"""
src/models/churn_model.py
---------------------------
Churn prediction model for customer_churn.csv.

Two models are available:
  - RandomForestClassifier  (primary — better accuracy)
  - LogisticRegression      (secondary — interpretable)

Both share the same fit/predict interface so they are interchangeable.

Churn rate in dataset: 10.6% → class imbalance handled with class_weight='balanced'
"""

import logging
import pickle
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_TYPE = Literal["random_forest", "logistic_regression"]

# Tuned for the 500-row, 10.6% churn dataset
RF_PARAMS = {
    "n_estimators":  200,
    "max_depth":     8,
    "min_samples_leaf": 5,
    "class_weight":  "balanced",   # compensate for 10:1 class imbalance
    "random_state":  42,
    "n_jobs":        -1,
}

LR_PARAMS = {
    "C":             1.0,
    "max_iter":      1000,
    "class_weight":  "balanced",
    "random_state":  42,
    "solver":        "lbfgs",
}

CHURN_LABEL_MAP = {0: "No Churn", 1: "Churn"}


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_churn_model(
    model_type: MODEL_TYPE = "random_forest",
) -> RandomForestClassifier | LogisticRegression:
    """
    Build a churn classification model (not yet fitted).

    Parameters
    ----------
    model_type : 'random_forest' (default) or 'logistic_regression'

    Returns
    -------
    Unfitted sklearn estimator.
    """
    if model_type == "random_forest":
        model = RandomForestClassifier(**RF_PARAMS)
        logger.info("Built RandomForestClassifier — n_estimators=%d", RF_PARAMS["n_estimators"])
    elif model_type == "logistic_regression":
        model = LogisticRegression(**LR_PARAMS)
        logger.info("Built LogisticRegression — C=%.2f", LR_PARAMS["C"])
    else:
        raise ValueError(f"Unknown model_type: {model_type!r}")

    return model


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_churn_model(
    model: RandomForestClassifier | LogisticRegression,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Evaluate the fitted model on a test set.

    Returns
    -------
    dict with accuracy, roc_auc, classification_report, confusion_matrix
    """
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    roc_auc  = roc_auc_score(y_test, y_pred_prob)
    accuracy = (y_pred == y_test).mean()
    report   = classification_report(
        y_test, y_pred,
        target_names=["No Churn", "Churn"],
        output_dict=True,
    )
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()

    logger.info(
        "Evaluation — Accuracy: %.3f | ROC-AUC: %.3f",
        accuracy, roc_auc,
    )

    return {
        "accuracy":              round(accuracy, 4),
        "roc_auc":               round(roc_auc, 4),
        "classification_report": report,
        "confusion_matrix":      conf_matrix,
    }


def feature_importances(
    model: RandomForestClassifier,
    feature_names: list[str],
) -> list[dict]:
    """
    Return feature importances sorted descending (RF only).

    Returns
    -------
    List of {'feature': name, 'importance': float} dicts.
    """
    importances = model.feature_importances_
    ranked = sorted(
        zip(feature_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )
    return [{"feature": f, "importance": round(i, 4)} for f, i in ranked]


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_model(model, path: str) -> None:
    """Save any sklearn estimator to disk using pickle."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved to '%s'.", path)


def load_model(path: str):
    """Load a previously saved sklearn estimator."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded from '%s'.", path)
    return model
