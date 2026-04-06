"""
src/data_processing/sales_preprocessor.py
-------------------------------------------
Feature engineering and time series preprocessing for supermarket_sales.csv.

Dataset columns (2,000 rows, Jan-Dec 2023)
-------------------------------------------
  Invoice_ID    : str    — unique transaction ID
  Branch        : str    — 'A', 'B', or 'C'
  City          : str    — 'Yangon', 'Mandalay', 'Naypyitaw'
  Customer_Type : str    — 'Member' or 'Normal'
  Gender        : str    — 'Male' or 'Female'
  Product_Line  : str    — 6 categories
  Unit_Price    : float  — price per unit ($10-$100)
  Quantity      : int    — items bought (1-9)
  Tax           : float  — 5% tax amount
  Total         : float  — final transaction amount ($20-$500)
  Date          : str    — 'YYYY-MM-DD' format
  Time          : str    — 'HH:MM' format
  Payment       : str    — 'Credit card', 'Cash', 'Ewallet'
  Rating        : float  — customer satisfaction (4-10)

NOTE: Branch C has no sales on 2023-12-31, so its raw daily series
      ends on 2023-12-30.  aggregate_daily_sales() handles this by
      reindexing to the full 2023 calendar (Jan 1 - Dec 31, 365 days).
"""

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

SALES_DATA_PATH = "data/supermarket_sales.csv"
FULL_DATE_RANGE = pd.date_range("2023-01-01", "2023-12-31", freq="D")

PRODUCT_LINES = [
    "Food & Beverages",
    "Fashion Accessories",
    "Health & Beauty",
    "Sports & Travel",
    "Home & Lifestyle",
    "Electronic Accessories",
]

BRANCHES = ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Date / time engineering
# ---------------------------------------------------------------------------

def parse_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse Date + Time strings and extract rich temporal features.

    New columns added
    -----------------
    datetime   : Timestamp
    DayOfWeek  : 0=Mon ... 6=Sun
    Month      : 1-12
    Quarter    : 1-4
    IsWeekend  : 1 if Sat/Sun
    Hour       : 0-23
    """
    df = df.copy()
    df["datetime"]  = pd.to_datetime(df["Date"] + " " + df["Time"])
    df["DayOfWeek"] = df["datetime"].dt.dayofweek
    df["Month"]     = df["datetime"].dt.month
    df["Quarter"]   = df["datetime"].dt.quarter
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["Hour"]      = df["datetime"].dt.hour
    return df


# ---------------------------------------------------------------------------
# Aggregation helpers for time series
# ---------------------------------------------------------------------------

def aggregate_daily_sales(
    df: pd.DataFrame,
    branch: Optional[str] = None,
) -> pd.Series:
    """
    Aggregate transactions into a daily total revenue series covering
    all 365 days of 2023.

    Days with no transactions (e.g. Branch C on 2023-12-31) are filled
    with 0 via reindex so every branch always returns exactly 365 rows.

    Parameters
    ----------
    df     : raw sales DataFrame (must have 'Date' and 'Total' columns)
    branch : optional branch filter ('A', 'B', or 'C')

    Returns
    -------
    pd.Series — 365 entries indexed by date, values = daily total revenue
    """
    if branch:
        df = df[df["Branch"] == branch]

    daily = df.groupby("Date")["Total"].sum()
    daily.index = pd.to_datetime(daily.index)
    daily = daily.sort_index()

    # Always reindex to the full 2023 calendar; missing days get 0
    daily = daily.reindex(FULL_DATE_RANGE, fill_value=0)
    return daily


def aggregate_monthly_sales(
    df: pd.DataFrame,
    branch: Optional[str] = None,
) -> pd.Series:
    """Aggregate to monthly revenue totals (12 entries)."""
    if branch:
        df = df[df["Branch"] == branch]

    df = parse_datetime_features(df)
    return df.groupby("Month")["Total"].sum().sort_index()


def sales_by_product_line(df: pd.DataFrame) -> pd.DataFrame:
    """Return total revenue and average rating per product line."""
    return (
        df.groupby("Product_Line")
        .agg(
            Total_Revenue=("Total", "sum"),
            Avg_Rating=("Rating", "mean"),
            Transaction_Count=("Invoice_ID", "count"),
        )
        .round(2)
        .sort_values("Total_Revenue", ascending=False)
    )


def sales_by_branch(df: pd.DataFrame) -> pd.DataFrame:
    """Return performance summary per branch."""
    return (
        df.groupby("Branch")
        .agg(
            Total_Revenue=("Total", "sum"),
            Avg_Transaction=("Total", "mean"),
            Avg_Rating=("Rating", "mean"),
            Transaction_Count=("Invoice_ID", "count"),
        )
        .round(2)
    )


# ---------------------------------------------------------------------------
# Convenience loader
# ---------------------------------------------------------------------------

def load_sales_data(path: str = SALES_DATA_PATH) -> pd.DataFrame:
    """Load raw sales CSV."""
    df = pd.read_csv(path)
    logger.info(
        "Loaded sales data: %d transactions | %s to %s | Avg sale: $%.2f",
        len(df),
        df["Date"].min(),
        df["Date"].max(),
        df["Total"].mean(),
    )
    return df
