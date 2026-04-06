"""
src/training/train_sales.py
-----------------------------
Training pipeline for supermarket sales forecasting.

Dataset : data/supermarket_sales.csv
          2,000 transactions | Jan-Dec 2023 | Branches A, B, C

Run
---
  python src/training/train_sales.py

Output
------
  artefacts/sales_forecaster.pkl
"""

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_processing.sales_preprocessor import (
    aggregate_daily_sales,
    load_sales_data,
    sales_by_branch,
    sales_by_product_line,
)
from src.models.sales_forecast_model import SalesForecaster, evaluate_forecast

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DATA_PATH       = "data/supermarket_sales.csv"
FORECASTER_PATH = "artefacts/sales_forecaster.pkl"


def print_eda_summary(df: pd.DataFrame) -> None:
    logger.info("=== Sales EDA Summary ===")
    logger.info("Total transactions : %d", len(df))
    logger.info("Date range         : %s to %s", df["Date"].min(), df["Date"].max())
    logger.info("Total revenue      : $%.2f", df["Total"].sum())
    logger.info("Avg transaction    : $%.2f", df["Total"].mean())

    logger.info("\nRevenue by Branch:")
    for branch, row in sales_by_branch(df).iterrows():
        logger.info(
            "  Branch %s | Revenue: $%8.2f | Avg: $%6.2f | Transactions: %d",
            branch, row["Total_Revenue"], row["Avg_Transaction"], row["Transaction_Count"],
        )

    logger.info("\nRevenue by Product Line (top 3):")
    for pl, row in sales_by_product_line(df).head(3).iterrows():
        logger.info("  %-25s | Revenue: $%8.2f | Rating: %.2f", pl, row["Total_Revenue"], row["Avg_Rating"])


def main() -> None:
    logger.info("=== Sales Forecasting Training Pipeline ===")

    df = load_sales_data(DATA_PATH)
    print_eda_summary(df)

    # Holdout validation — last 30 days per branch
    logger.info("\nHoldout validation (last 30 days per branch):")
    for branch in ["A", "B", "C"]:
        daily   = aggregate_daily_sales(df, branch=branch)
        metrics = evaluate_forecast(daily, branch=branch, holdout_days=30)
        logger.info(
            "  Branch %s → RMSE: $%.2f | MAE: $%.2f | MAPE: %.1f%%",
            branch, metrics["rmse"], metrics["mae"], metrics["mape_pct"],
        )

    # Fit final model on ALL data
    logger.info("\nFitting final forecaster on full dataset...")
    forecaster = SalesForecaster()
    forecaster.fit(df)

    # Sample 7-day forecast for each branch
    logger.info("\nSample 7-day forecast:")
    for branch in ["A", "B", "C"]:
        preds = forecaster.predict(branch=branch, steps=7)
        total = preds["forecast"].sum()
        logger.info(
            "  Branch %s: 7-day total = $%.2f | daily avg = $%.2f",
            branch, total, total / 7,
        )

    forecaster.save(FORECASTER_PATH)
    logger.info("Training complete. Saved to '%s'.", FORECASTER_PATH)


if __name__ == "__main__":
    main()
