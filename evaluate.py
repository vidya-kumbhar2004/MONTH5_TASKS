"""
src/training/evaluate.py
--------------------------
Standalone evaluation script — loads saved artefacts and prints
a full report for both models against the real datasets.

Run
---
  python src/training/evaluate.py

Requires
--------
  artefacts/churn_model.pkl
  artefacts/churn_preprocessor.pkl
  artefacts/sales_forecaster.pkl
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_processing.churn_preprocessor import load_churn_data
from src.data_processing.sales_preprocessor import (
    aggregate_daily_sales,
    load_sales_data,
    sales_by_branch,
    sales_by_product_line,
)
from src.models.churn_model import evaluate_churn_model, feature_importances
from src.models.sales_forecast_model import evaluate_forecast

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SEPARATOR = "=" * 60


# ---------------------------------------------------------------------------
# Churn evaluation
# ---------------------------------------------------------------------------

def evaluate_churn(
    data_path:        str = "data/customer_churn.csv",
    model_path:       str = "artefacts/churn_model.pkl",
    preprocessor_path: str = "artefacts/churn_preprocessor.pkl",
) -> None:
    """Load saved churn artefacts and print full evaluation report."""
    from sklearn.model_selection import train_test_split

    print(f"\n{SEPARATOR}")
    print("  CHURN MODEL EVALUATION")
    print(f"  Dataset : {data_path}  (500 customers, 10.6% churn rate)")
    print(SEPARATOR)

    # Load
    df = load_churn_data(data_path)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(preprocessor_path, "rb") as f:
        preprocessor = pickle.load(f)

    # Reproduce the same 80/20 test split used during training
    _, test_df = train_test_split(
        df, test_size=0.20, stratify=df["Churn"], random_state=42
    )
    X_test = preprocessor.transform(test_df)
    y_test = test_df["Churn"].to_numpy(dtype=np.int32)

    metrics = evaluate_churn_model(model, X_test, y_test)

    print(f"\n  Accuracy  : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.1f}%)")
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")

    # Per-class report
    report = metrics["classification_report"]
    print(f"\n  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print(f"  {'-'*52}")
    for label in ["No Churn", "Churn"]:
        r = report[label]
        print(
            f"  {label:<12} {r['precision']:>10.3f} {r['recall']:>10.3f}"
            f" {r['f1-score']:>10.3f} {int(r['support']):>10}"
        )
    wa = report["weighted avg"]
    print(f"  {'Weighted':.<12} {wa['precision']:>10.3f} {wa['recall']:>10.3f} {wa['f1-score']:>10.3f}")

    # Confusion matrix
    cm = metrics["confusion_matrix"]
    print(f"\n  Confusion Matrix:")
    print(f"  {'':>14} {'Pred No Churn':>14} {'Pred Churn':>12}")
    print(f"  {'Actual No Churn':>14} {cm[0][0]:>14} {cm[0][1]:>12}")
    print(f"  {'Actual Churn':>14} {cm[1][0]:>14} {cm[1][1]:>12}")

    # Feature importances
    imps = feature_importances(model, preprocessor.feature_names)
    print(f"\n  Top Feature Importances:")
    for item in imps[:7]:
        bar = "█" * int(item["importance"] * 40)
        print(f"  {item['feature']:<22} {item['importance']:.4f}  {bar}")


# ---------------------------------------------------------------------------
# Sales evaluation
# ---------------------------------------------------------------------------

def evaluate_sales(
    data_path:       str = "data/supermarket_sales.csv",
    forecaster_path: str = "artefacts/sales_forecaster.pkl",
    holdout_days:    int = 30,
) -> None:
    """Load saved forecaster and print holdout + summary report."""
    print(f"\n{SEPARATOR}")
    print("  SALES FORECASTING EVALUATION")
    print(f"  Dataset : {data_path}  (2,000 transactions, Jan–Dec 2023)")
    print(SEPARATOR)

    df = load_sales_data(data_path)

    print(f"\n  Dataset Summary:")
    print(f"  Total revenue      : ${df['Total'].sum():,.2f}")
    print(f"  Avg transaction    : ${df['Total'].mean():.2f}")
    print(f"  Date range         : {df['Date'].min()} → {df['Date'].max()}")

    # Branch summary
    print(f"\n  Revenue by Branch:")
    for branch, row in sales_by_branch(df).iterrows():
        print(
            f"  Branch {branch} | Revenue: ${row['Total_Revenue']:>9,.2f}"
            f" | Avg: ${row['Avg_Transaction']:>6.2f}"
            f" | Transactions: {int(row['Transaction_Count'])}"
        )

    # Product lines
    print(f"\n  Top 3 Product Lines by Revenue:")
    for pl, row in sales_by_product_line(df).head(3).iterrows():
        print(f"  {pl:<25} ${row['Total_Revenue']:>9,.2f}  (rating {row['Avg_Rating']:.2f})")

    # Holdout forecast accuracy per branch
    print(f"\n  Holdout Validation (last {holdout_days} days per branch):")
    print(f"  {'Branch':>8} {'RMSE ($)':>12} {'MAE ($)':>12} {'MAPE (%)':>12}")
    print(f"  {'-'*48}")
    for branch in ["A", "B", "C"]:
        daily   = aggregate_daily_sales(df, branch=branch)
        metrics = evaluate_forecast(daily, branch=branch, holdout_days=holdout_days)
        print(
            f"  {branch:>8} {metrics['rmse']:>12.2f}"
            f" {metrics['mae']:>12.2f} {metrics['mape_pct']:>11.1f}%"
        )

    # Load saved forecaster and show next-14-day forecast
    with open(forecaster_path, "rb") as f:
        forecaster = pickle.load(f)

    print(f"\n  14-Day Revenue Forecast (post 2023-12-31):")
    print(f"  {'Branch':>8} {'7-Day Total':>14} {'14-Day Total':>14} {'Daily Avg':>12}")
    print(f"  {'-'*52}")
    for branch in ["A", "B", "C"]:
        preds     = forecaster.predict(branch=branch, steps=14)
        total_7   = preds["forecast"].iloc[:7].sum()
        total_14  = preds["forecast"].sum()
        daily_avg = total_14 / 14
        print(f"  {branch:>8} ${total_7:>12,.2f} ${total_14:>12,.2f} ${daily_avg:>10,.2f}")

    print(f"\n{SEPARATOR}")
    print("  Evaluation complete.")
    print(SEPARATOR)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate both trained models.")
    parser.add_argument("--churn-data",     default="data/customer_churn.csv")
    parser.add_argument("--sales-data",     default="data/supermarket_sales.csv")
    parser.add_argument("--churn-model",    default="artefacts/churn_model.pkl")
    parser.add_argument("--churn-pp",       default="artefacts/churn_preprocessor.pkl")
    parser.add_argument("--sales-model",    default="artefacts/sales_forecaster.pkl")
    parser.add_argument("--holdout-days",   default=30, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_churn(args.churn_data, args.churn_model, args.churn_pp)
    evaluate_sales(args.sales_data, args.sales_model, args.holdout_days)


if __name__ == "__main__":
    main()
