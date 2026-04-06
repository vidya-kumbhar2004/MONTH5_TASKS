"""
scripts/run_tests.py
---------------------
Standalone test runner — executes all project tests without pytest.
Run from project root:  python scripts/run_tests.py
"""

import sys
import threading
import traceback

sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------

PASSED = []
FAILED = []


def check(name: str, fn) -> None:
    try:
        fn()
        PASSED.append(name)
        print(f"  ✅  {name}")
    except Exception as exc:
        FAILED.append(name)
        print(f"  ❌  {name}")
        print(f"       {exc}")


# ---------------------------------------------------------------------------
# Load real datasets once
# ---------------------------------------------------------------------------

churn_df = pd.read_csv("data/customer_churn.csv")
sales_df = pd.read_csv("data/supermarket_sales.csv")


# ===========================================================================
# 1. ChurnPreprocessor
# ===========================================================================

print("\n── 1. ChurnPreprocessor ─────────────────────────────────────")

from src.data_processing.churn_preprocessor import ChurnPreprocessor, engineer_features


def test_fit_transform_shape():
    pp = ChurnPreprocessor()
    X, y = pp.fit_transform(churn_df)
    assert X.shape[0] == 500, f"Expected 500 rows, got {X.shape[0]}"
    assert X.shape[1] > 0
    assert y.shape == (500,)


check("fit_transform → (500, N) features + 500 labels", test_fit_transform_shape)


def test_churn_rate():
    pp = ChurnPreprocessor()
    _, y = pp.fit_transform(churn_df)
    assert y.sum() == 53, f"Expected 53 churners, got {y.sum()}"


check("churn rate 10.6% — 53 churners out of 500", test_churn_rate)


def test_labels_binary():
    pp = ChurnPreprocessor()
    _, y = pp.fit_transform(churn_df)
    assert set(np.unique(y)).issubset({0, 1})


check("labels are binary 0/1", test_labels_binary)


def test_charges_per_month():
    result = engineer_features(churn_df)
    assert "ChargesPerMonth" in result.columns
    assert (result["ChargesPerMonth"] > 0).all()


check("ChargesPerMonth engineered and > 0", test_charges_per_month)


def test_high_value_flag():
    result = engineer_features(churn_df)
    assert set(result["HighValueCustomer"].unique()).issubset({0, 1})


check("HighValueCustomer is binary 0/1", test_high_value_flag)


def test_long_term_flag():
    result = engineer_features(churn_df)
    assert set(result["LongTermCustomer"].unique()).issubset({0, 1})


check("LongTermCustomer is binary 0/1", test_long_term_flag)


def test_transform_before_fit_raises():
    pp = ChurnPreprocessor()
    try:
        pp.transform(churn_df)
        raise AssertionError("Should have raised RuntimeError")
    except RuntimeError:
        pass


check("transform() before fit() raises RuntimeError", test_transform_before_fit_raises)


def test_save_load_consistency(tmp_dir="/tmp/test_churn_pp.pkl"):
    import pickle
    pp1 = ChurnPreprocessor()
    X1, _ = pp1.fit_transform(churn_df)
    with open(tmp_dir, "wb") as f:
        pickle.dump(pp1, f)
    with open(tmp_dir, "rb") as f:
        pp2 = pickle.load(f)
    X2 = pp2.transform(churn_df)
    np.testing.assert_array_almost_equal(X1, X2)


check("save/load preprocessor preserves output", test_save_load_consistency)


# ===========================================================================
# 2. SalesPreprocessor
# ===========================================================================

print("\n── 2. SalesPreprocessor ─────────────────────────────────────")

from src.data_processing.sales_preprocessor import (
    aggregate_daily_sales,
    parse_datetime_features,
    sales_by_branch,
    sales_by_product_line,
)


def test_overall_daily_365():
    daily = aggregate_daily_sales(sales_df)
    assert len(daily) == 365, f"Expected 365, got {len(daily)}"


check("overall daily series = 365 rows", test_overall_daily_365)


def test_branch_daily_365():
    for branch in ["A", "B", "C"]:
        daily = aggregate_daily_sales(sales_df, branch=branch)
        assert len(daily) == 365, f"Branch {branch}: expected 365, got {len(daily)}"


check("per-branch daily = 365 (Branch C zero-filled for missing days)", test_branch_daily_365)


def test_daily_non_negative():
    for branch in ["A", "B", "C"]:
        daily = aggregate_daily_sales(sales_df, branch=branch)
        assert (daily >= 0).all()


check("all daily revenue values >= 0", test_daily_non_negative)


def test_datetime_columns():
    result = parse_datetime_features(sales_df)
    for col in ["DayOfWeek", "Month", "Quarter", "IsWeekend", "Hour"]:
        assert col in result.columns, f"Missing: {col}"


check("parse_datetime_features adds all 5 calendar columns", test_datetime_columns)


def test_all_12_months():
    result = parse_datetime_features(sales_df)
    assert result["Month"].min() == 1
    assert result["Month"].max() == 12


check("all 12 months of 2023 present in data", test_all_12_months)


def test_is_weekend_binary():
    result = parse_datetime_features(sales_df)
    assert set(result["IsWeekend"].unique()).issubset({0, 1})


check("IsWeekend is binary 0/1", test_is_weekend_binary)


def test_three_branches():
    result = sales_by_branch(sales_df)
    assert set(result.index) == {"A", "B", "C"}


check("sales_by_branch returns exactly A, B, C", test_three_branches)


def test_six_product_lines():
    result = sales_by_product_line(sales_df)
    assert len(result) == 6, f"Expected 6 product lines, got {len(result)}"


check("sales_by_product_line returns all 6 product lines", test_six_product_lines)


def test_revenue_sum_matches():
    result = sales_by_branch(sales_df)
    assert abs(result["Total_Revenue"].sum() - sales_df["Total"].sum()) < 1.0


check("branch revenues sum == dataset total ($519,280)", test_revenue_sum_matches)


# ===========================================================================
# 3. ChurnModel
# ===========================================================================

print("\n── 3. ChurnModel ────────────────────────────────────────────")

from src.models.churn_model import (
    build_churn_model,
    evaluate_churn_model,
    feature_importances,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def test_build_rf():
    model = build_churn_model("random_forest")
    assert isinstance(model, RandomForestClassifier)


check("build_churn_model('random_forest') returns RF", test_build_rf)


def test_build_lr():
    model = build_churn_model("logistic_regression")
    assert isinstance(model, LogisticRegression)


check("build_churn_model('logistic_regression') returns LR", test_build_lr)


def test_bad_model_type():
    try:
        build_churn_model("xgboost")
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass


check("unknown model_type raises ValueError", test_bad_model_type)


def test_rf_accuracy_on_real_data():
    pp = ChurnPreprocessor()
    train_df, test_df = train_test_split(
        churn_df, test_size=0.2, stratify=churn_df["Churn"], random_state=42
    )
    X_train, y_train = pp.fit_transform(train_df)
    X_test           = pp.transform(test_df)
    y_test           = test_df["Churn"].to_numpy()

    model = build_churn_model("random_forest")
    model.fit(X_train, y_train)
    metrics = evaluate_churn_model(model, X_test, y_test)

    assert metrics["accuracy"] > 0.70, f"Accuracy too low: {metrics['accuracy']:.3f}"
    assert metrics["roc_auc"]  > 0.75, f"ROC-AUC too low: {metrics['roc_auc']:.3f}"
    assert "confusion_matrix" in metrics


check("RF: accuracy > 70% and ROC-AUC > 75% on real 80/20 split", test_rf_accuracy_on_real_data)


def test_feature_importances_sum_to_one():
    pp = ChurnPreprocessor()
    X, y = pp.fit_transform(churn_df)
    model = build_churn_model("random_forest")
    model.fit(X, y)
    imps  = feature_importances(model, pp.feature_names)
    total = sum(i["importance"] for i in imps)
    assert abs(total - 1.0) < 0.01, f"Importances sum to {total:.4f}"


check("feature importances sum to 1.0", test_feature_importances_sum_to_one)


def test_balanced_class_weight():
    """class_weight='balanced' must be set so minority churn class is not ignored."""
    model = build_churn_model("random_forest")
    assert model.class_weight == "balanced"


check("model has class_weight='balanced' for imbalanced data", test_balanced_class_weight)


# ===========================================================================
# 4. SalesForecaster
# ===========================================================================

print("\n── 4. SalesForecaster ───────────────────────────────────────")

from src.models.sales_forecast_model import SalesForecaster, evaluate_forecast


def test_forecaster_fit_predict_all_branches():
    fc = SalesForecaster()
    fc.fit(sales_df)
    for branch in ["A", "B", "C"]:
        preds = fc.predict(branch=branch, steps=7)
        assert isinstance(preds, pd.DataFrame), "Must return DataFrame"
        assert len(preds) == 7
        assert "forecast" in preds.columns
        assert "lower_ci" in preds.columns
        assert "upper_ci" in preds.columns


check("fit + predict 7 days for all branches (A/B/C)", test_forecaster_fit_predict_all_branches)


def test_forecast_lower_ci_non_negative():
    fc = SalesForecaster()
    fc.fit(sales_df)
    preds = fc.predict(branch="A", steps=14)
    assert (preds["lower_ci"] >= 0).all(), "lower_ci should be clipped to 0"


check("forecast lower_ci >= 0 (clipped)", test_forecast_lower_ci_non_negative)


def test_forecast_upper_ge_lower():
    fc = SalesForecaster()
    fc.fit(sales_df)
    for b in ["A", "B", "C"]:
        preds = fc.predict(branch=b, steps=7)
        assert (preds["upper_ci"] >= preds["lower_ci"]).all()


check("upper_ci >= lower_ci for all branches", test_forecast_upper_ge_lower)


def test_invalid_branch_raises():
    fc = SalesForecaster()
    fc.fit(sales_df)
    try:
        fc.predict(branch="Z", steps=7)
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass


check("invalid branch 'Z' raises ValueError", test_invalid_branch_raises)


def test_predict_before_fit_raises():
    try:
        SalesForecaster().predict("A", steps=7)
        raise AssertionError("Should have raised RuntimeError")
    except RuntimeError:
        pass


check("predict() before fit() raises RuntimeError", test_predict_before_fit_raises)


def test_holdout_evaluation():
    daily   = aggregate_daily_sales(sales_df, branch="B")
    metrics = evaluate_forecast(daily, branch="B", holdout_days=30)
    assert metrics["rmse"] > 0
    assert metrics["mae"]  > 0
    assert 0 <= metrics["mape_pct"] <= 200


check("holdout evaluation returns positive RMSE/MAE/MAPE", test_holdout_evaluation)


def test_save_load_forecaster(tmp_path="/tmp/test_forecaster.pkl"):
    fc = SalesForecaster()
    fc.fit(sales_df)
    fc.save(tmp_path)
    fc2    = SalesForecaster.load(tmp_path)
    preds1 = fc.predict("C", steps=5)["forecast"].tolist()
    preds2 = fc2.predict("C", steps=5)["forecast"].tolist()
    assert preds1 == preds2


check("save/load forecaster preserves predictions", test_save_load_forecaster)


# ===========================================================================
# 5. MetricsTracker
# ===========================================================================

print("\n── 5. MetricsTracker ────────────────────────────────────────")

from src.monitoring.tracker import MetricsTracker


def test_initial_state():
    t = MetricsTracker()
    s = t.summary()
    assert s["total_requests"] == 0
    assert s["error_count"]    == 0
    assert s["error_rate_pct"] == 0.0


check("initial state: all counters zero", test_initial_state)


def test_records_two_requests():
    t = MetricsTracker()
    t.record_request("/predict/churn", latency_ms=100.0, status_code=200)
    t.record_request("/predict/sales", latency_ms=150.0, status_code=200)
    assert t.summary()["total_requests"] == 2
    assert t.summary()["error_count"]    == 0


check("records 2 successful requests correctly", test_records_two_requests)


def test_error_counting():
    t = MetricsTracker()
    t.record_request("/predict/churn", latency_ms=90.0, status_code=500)
    t.record_request("/predict/sales", latency_ms=80.0, status_code=200)
    assert t.summary()["error_count"]    == 1
    assert t.summary()["error_rate_pct"] == 50.0


check("counts errors and calculates 50% error rate", test_error_counting)


def test_latency_average():
    t = MetricsTracker()
    t.record_request("/health", latency_ms=100.0, status_code=200)
    t.record_request("/health", latency_ms=200.0, status_code=200)
    avg = t.summary()["latency_ms"]["avg"]
    assert abs(avg - 150.0) < 1.0, f"Expected 150ms avg, got {avg}"


check("latency average (100ms + 200ms) = 150ms", test_latency_average)


def test_per_endpoint_tracking():
    t = MetricsTracker()
    t.record_request("/predict/churn", 100, 200)
    t.record_request("/predict/churn", 120, 200)
    t.record_request("/predict/sales", 90,  200)
    per_ep = t.summary()["requests_per_endpoint"]
    assert per_ep["/predict/churn"] == 2
    assert per_ep["/predict/sales"] == 1


check("tracks per-endpoint request counts", test_per_endpoint_tracking)


def test_thread_safety():
    t = MetricsTracker()
    errors = []

    def worker():
        try:
            for _ in range(50):
                t.record_request("/predict/churn", latency_ms=10.0, status_code=200)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(errors) == 0, f"Thread errors: {errors}"
    assert t.summary()["total_requests"] == 500


check("thread safety: 10 threads × 50 requests = 500 total", test_thread_safety)


# ===========================================================================
# Summary
# ===========================================================================

total = len(PASSED) + len(FAILED)
print(f"\n{'=' * 55}")
if not FAILED:
    print(f"  🎉  ALL {total} TESTS PASSED")
else:
    print(f"  {len(PASSED)}/{total} passed  —  {len(FAILED)} FAILED")
    for name in FAILED:
        print(f"    ✗ {name}")
print(f"{'=' * 55}")

sys.exit(0 if not FAILED else 1)
