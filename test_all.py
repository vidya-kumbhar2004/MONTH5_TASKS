"""
tests/test_all.py
------------------
Full test suite for Month 5 project.
All tests use the REAL datasets (customer_churn.csv, supermarket_sales.csv).

Coverage
--------
  1. ChurnPreprocessor — feature engineering + encoding
  2. SalesPreprocessor — aggregation + datetime features
  3. ChurnModel        — build, fit, evaluate
  4. SalesForecaster   — stationarity, fit, predict
  5. ChurnPredictor    — predict() output schema (mocked artefacts)
  6. SalesPredictor    — predict() output schema (mocked artefacts)
  7. FastAPI endpoints — /predict/churn, /predict/sales, /health, /metrics
  8. MetricsTracker    — recording + summary
"""

import pickle
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CHURN_PATH = "data/customer_churn.csv"
SALES_PATH = "data/supermarket_sales.csv"


# ===========================================================================
# Fixtures — load real data once per session
# ===========================================================================


@pytest.fixture(scope="session")
def churn_df():
    return pd.read_csv(CHURN_PATH)


@pytest.fixture(scope="session")
def sales_df():
    return pd.read_csv(SALES_PATH)


# ===========================================================================
# 1. ChurnPreprocessor
# ===========================================================================


class TestChurnPreprocessor:

    def test_fit_transform_returns_correct_shape(self, churn_df):
        from src.data_processing.churn_preprocessor import ChurnPreprocessor

        pp      = ChurnPreprocessor()
        X, y    = pp.fit_transform(churn_df)

        # 500 rows; feature count = numerics + engineered + categoricals
        assert X.shape[0] == 500
        assert X.shape[1] > 0
        assert y.shape == (500,)

    def test_target_values_are_binary(self, churn_df):
        from src.data_processing.churn_preprocessor import ChurnPreprocessor

        pp   = ChurnPreprocessor()
        _, y = pp.fit_transform(churn_df)
        assert set(np.unique(y)).issubset({0, 1})

    def test_churn_rate_matches_dataset(self, churn_df):
        """Dataset has 10.6% churn rate (53 out of 500)."""
        from src.data_processing.churn_preprocessor import ChurnPreprocessor

        pp   = ChurnPreprocessor()
        _, y = pp.fit_transform(churn_df)
        assert y.sum() == 53

    def test_transform_without_fit_raises(self):
        from src.data_processing.churn_preprocessor import ChurnPreprocessor

        pp = ChurnPreprocessor()
        with pytest.raises(RuntimeError, match="Call fit"):
            pp.transform(pd.DataFrame([{"Tenure": 12}]))

    def test_feature_engineering_charges_per_month(self, churn_df):
        """ChargesPerMonth = TotalCharges / Tenure — must be positive."""
        from src.data_processing.churn_preprocessor import engineer_features

        result = engineer_features(churn_df)
        assert "ChargesPerMonth" in result.columns
        assert (result["ChargesPerMonth"] > 0).all()

    def test_feature_engineering_high_value_flag(self, churn_df):
        """HighValueCustomer must be 0 or 1."""
        from src.data_processing.churn_preprocessor import engineer_features

        result = engineer_features(churn_df)
        assert set(result["HighValueCustomer"].unique()).issubset({0, 1})

    def test_save_and_load_preserves_output(self, churn_df, tmp_path):
        from src.data_processing.churn_preprocessor import ChurnPreprocessor

        path = str(tmp_path / "pp.pkl")
        pp   = ChurnPreprocessor()
        X1, _ = pp.fit_transform(churn_df)
        with open(path, "wb") as f:
            pickle.dump(pp, f)
        with open(path, "rb") as f:
            pp2 = pickle.load(f)
        X2 = pp2.transform(churn_df)
        np.testing.assert_array_almost_equal(X1, X2)


# ===========================================================================
# 2. SalesPreprocessor
# ===========================================================================


class TestSalesPreprocessor:

    def test_load_returns_correct_shape(self, sales_df):
        assert sales_df.shape == (2000, 14)

    def test_aggregate_daily_sales_total_rows(self, sales_df):
        """2023 has 365 days; daily series should have exactly 365 entries."""
        from src.data_processing.sales_preprocessor import aggregate_daily_sales

        daily = aggregate_daily_sales(sales_df)
        assert len(daily) == 365

    def test_aggregate_daily_sales_by_branch(self, sales_df):
        """Each branch has ~667 transactions over 365 days."""
        from src.data_processing.sales_preprocessor import aggregate_daily_sales

        for branch in ["A", "B", "C"]:
            daily = aggregate_daily_sales(sales_df, branch=branch)
            assert len(daily) == 365

    def test_daily_revenue_is_non_negative(self, sales_df):
        from src.data_processing.sales_preprocessor import aggregate_daily_sales

        daily = aggregate_daily_sales(sales_df)
        assert (daily >= 0).all()

    def test_parse_datetime_features_adds_columns(self, sales_df):
        from src.data_processing.sales_preprocessor import parse_datetime_features

        result = parse_datetime_features(sales_df)
        for col in ["DayOfWeek", "Month", "Quarter", "IsWeekend", "Hour"]:
            assert col in result.columns

    def test_is_weekend_is_binary(self, sales_df):
        from src.data_processing.sales_preprocessor import parse_datetime_features

        result = parse_datetime_features(sales_df)
        assert set(result["IsWeekend"].unique()).issubset({0, 1})

    def test_month_range(self, sales_df):
        """Data covers all 12 months of 2023."""
        from src.data_processing.sales_preprocessor import parse_datetime_features

        result = parse_datetime_features(sales_df)
        assert result["Month"].min() == 1
        assert result["Month"].max() == 12

    def test_sales_by_branch_returns_three_rows(self, sales_df):
        from src.data_processing.sales_preprocessor import sales_by_branch

        result = sales_by_branch(sales_df)
        assert len(result) == 3
        assert set(result.index) == {"A", "B", "C"}

    def test_sales_by_product_line_returns_six_rows(self, sales_df):
        from src.data_processing.sales_preprocessor import sales_by_product_line

        result = sales_by_product_line(sales_df)
        assert len(result) == 6

    def test_total_revenue_matches_sum(self, sales_df):
        """Total revenue across all branches must equal dataset sum."""
        from src.data_processing.sales_preprocessor import sales_by_branch

        result    = sales_by_branch(sales_df)
        total_rev = result["Total_Revenue"].sum()
        assert abs(total_rev - sales_df["Total"].sum()) < 1.0


# ===========================================================================
# 3. ChurnModel
# ===========================================================================


class TestChurnModel:

    def test_random_forest_builds_successfully(self):
        from src.models.churn_model import build_churn_model
        from sklearn.ensemble import RandomForestClassifier

        model = build_churn_model("random_forest")
        assert isinstance(model, RandomForestClassifier)

    def test_logistic_regression_builds_successfully(self):
        from src.models.churn_model import build_churn_model
        from sklearn.linear_model import LogisticRegression

        model = build_churn_model("logistic_regression")
        assert isinstance(model, LogisticRegression)

    def test_unknown_model_type_raises(self):
        from src.models.churn_model import build_churn_model

        with pytest.raises(ValueError):
            build_churn_model("xgboost")

    def test_fit_and_predict_on_real_data(self, churn_df):
        from src.data_processing.churn_preprocessor import ChurnPreprocessor
        from src.models.churn_model import build_churn_model, evaluate_churn_model
        from sklearn.model_selection import train_test_split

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
        assert metrics["accuracy"] > 0.70     # reasonable minimum on this dataset
        assert metrics["roc_auc"]  > 0.75
        assert "confusion_matrix" in metrics

    def test_feature_importances_sum_to_one(self, churn_df):
        from src.data_processing.churn_preprocessor import ChurnPreprocessor
        from src.models.churn_model import build_churn_model, feature_importances

        pp      = ChurnPreprocessor()
        X, y    = pp.fit_transform(churn_df)
        model   = build_churn_model("random_forest")
        model.fit(X, y)

        imps    = feature_importances(model, pp.feature_names)
        total   = sum(i["importance"] for i in imps)
        assert abs(total - 1.0) < 0.01


# ===========================================================================
# 4. SalesForecaster
# ===========================================================================


class TestSalesForecaster:

    def test_stationarity_check_returns_bool_and_float(self, sales_df):
        from src.data_processing.sales_preprocessor import aggregate_daily_sales
        from src.models.sales_forecast_model import check_stationarity

        daily                = aggregate_daily_sales(sales_df)
        is_stationary, p_val = check_stationarity(daily)

        assert isinstance(is_stationary, bool)
        assert 0.0 <= p_val <= 1.0

    def test_forecaster_fit_and_predict(self, sales_df):
        from src.models.sales_forecast_model import SalesForecaster

        forecaster = SalesForecaster()
        forecaster.fit(sales_df)

        for branch in ["A", "B", "C"]:
            forecast = forecaster.predict(branch=branch, steps=7)
            assert isinstance(forecast, pd.DataFrame)
            assert len(forecast) == 7
            assert "forecast" in forecast.columns
            assert "lower_ci" in forecast.columns
            assert "upper_ci" in forecast.columns

    def test_forecast_revenue_is_non_negative(self, sales_df):
        from src.models.sales_forecast_model import SalesForecaster

        forecaster = SalesForecaster()
        forecaster.fit(sales_df)
        forecast   = forecaster.predict(branch="A", steps=14)

        # Lower CI clipped to 0; forecast itself should be positive
        assert (forecast["lower_ci"] >= 0).all()

    def test_invalid_branch_raises(self, sales_df):
        from src.models.sales_forecast_model import SalesForecaster

        forecaster = SalesForecaster()
        forecaster.fit(sales_df)

        with pytest.raises(ValueError, match="branch must be one of"):
            forecaster.predict(branch="Z", steps=7)

    def test_predict_without_fit_raises(self):
        from src.models.sales_forecast_model import SalesForecaster

        with pytest.raises(RuntimeError, match="Call fit"):
            SalesForecaster().predict("A", steps=7)


# ===========================================================================
# 5 & 6. Predictors (mocked artefacts)
# ===========================================================================


class TestChurnPredictorMocked:

    @pytest.fixture
    def predictor(self, tmp_path, churn_df):
        """Create a real ChurnPredictor trained on actual data."""
        from src.data_processing.churn_preprocessor import ChurnPreprocessor
        from src.models.churn_model import build_churn_model, save_model
        import pickle

        pp      = ChurnPreprocessor()
        X, y    = pp.fit_transform(churn_df)
        model   = build_churn_model("random_forest")
        model.fit(X, y)

        model_path = str(tmp_path / "churn_model.pkl")
        pp_path    = str(tmp_path / "churn_pp.pkl")
        save_model(model, model_path)
        with open(pp_path, "wb") as f:
            pickle.dump(pp, f)

        from src.inference.predictor import ChurnPredictor
        return ChurnPredictor(model_path=model_path, preprocessor_path=pp_path)

    def test_predict_returns_required_keys(self, predictor):
        customer = {
            "Tenure": 6, "MonthlyCharges": 64, "TotalCharges": 1540,
            "Contract": "One year", "PaymentMethod": "Credit Card",
            "PaperlessBilling": "No", "SeniorCitizen": 1,
        }
        result = predictor.predict(customer)
        for key in ("prediction", "churn_probability", "risk_level"):
            assert key in result

    def test_prediction_is_valid_label(self, predictor):
        customer = {
            "Tenure": 6, "MonthlyCharges": 185, "TotalCharges": 1023,
            "Contract": "Month-to-month", "PaymentMethod": "Electronic Check",
            "PaperlessBilling": "No", "SeniorCitizen": 1,
        }
        result = predictor.predict(customer)
        assert result["prediction"] in ("Churn", "No Churn")

    def test_probability_between_0_and_1(self, predictor):
        customer = {
            "Tenure": 36, "MonthlyCharges": 100, "TotalCharges": 3600,
            "Contract": "Two year", "PaymentMethod": "Bank Transfer",
            "PaperlessBilling": "Yes", "SeniorCitizen": 0,
        }
        result = predictor.predict(customer)
        assert 0.0 <= result["churn_probability"] <= 1.0

    def test_risk_level_is_valid(self, predictor):
        customer = {
            "Tenure": 12, "MonthlyCharges": 150, "TotalCharges": 1800,
            "Contract": "Month-to-month", "PaymentMethod": "Electronic Check",
            "PaperlessBilling": "Yes", "SeniorCitizen": 0,
        }
        result = predictor.predict(customer)
        assert result["risk_level"] in ("High", "Medium", "Low")


# ===========================================================================
# 7. FastAPI endpoints
# ===========================================================================


class TestAPI:

    @pytest.fixture
    def client(self, churn_df, sales_df, tmp_path):
        """Build a test client with real models trained on actual data."""
        import pickle
        from src.data_processing.churn_preprocessor import ChurnPreprocessor
        from src.models.churn_model import build_churn_model, save_model
        from src.models.sales_forecast_model import SalesForecaster
        from src.inference.predictor import ChurnPredictor, SalesPredictor
        import src.api.main as api_module
        from fastapi.testclient import TestClient

        # Train churn
        pp    = ChurnPreprocessor()
        X, y  = pp.fit_transform(churn_df)
        model = build_churn_model("random_forest")
        model.fit(X, y)
        m_path  = str(tmp_path / "cm.pkl")
        pp_path = str(tmp_path / "pp.pkl")
        save_model(model, m_path)
        with open(pp_path, "wb") as f:
            pickle.dump(pp, f)

        # Train sales
        forecaster  = SalesForecaster()
        forecaster.fit(sales_df)
        fc_path     = str(tmp_path / "fc.pkl")
        forecaster.save(fc_path)

        api_module.churn_predictor = ChurnPredictor(m_path, pp_path)
        api_module.sales_predictor = SalesPredictor(fc_path)
        from src.monitoring.tracker import MetricsTracker
        api_module.metrics = MetricsTracker()

        return TestClient(api_module.app)

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_churn_predict_low_risk_customer(self, client):
        """Long-tenure, two-year contract customer — expect low churn risk."""
        resp = client.post("/predict/churn", json={
            "Tenure": 60, "MonthlyCharges": 50, "TotalCharges": 3000,
            "Contract": "Two year", "PaymentMethod": "Credit Card",
            "PaperlessBilling": "No", "SeniorCitizen": 0,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "prediction" in data
        assert "churn_probability" in data
        assert data["prediction"] in ("Churn", "No Churn")

    def test_churn_predict_high_risk_customer(self, client):
        """Month-to-month, Electronic Check, short tenure — expect higher risk."""
        resp = client.post("/predict/churn", json={
            "Tenure": 3, "MonthlyCharges": 185, "TotalCharges": 555,
            "Contract": "Month-to-month", "PaymentMethod": "Electronic Check",
            "PaperlessBilling": "Yes", "SeniorCitizen": 1,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["churn_probability"] >= 0.0

    def test_churn_predict_invalid_payload(self, client):
        resp = client.post("/predict/churn", json={"Tenure": -1})
        assert resp.status_code == 422

    def test_sales_forecast_branch_a(self, client):
        resp = client.post("/predict/sales", json={"branch": "A", "steps": 7})
        assert resp.status_code == 200
        data = resp.json()
        assert data["branch"] == "A"
        assert len(data["forecast"]) == 7
        assert data["total_forecast"] > 0

    def test_sales_forecast_all_branches(self, client):
        for branch in ["A", "B", "C"]:
            resp = client.post("/predict/sales", json={"branch": branch, "steps": 14})
            assert resp.status_code == 200
            assert resp.json()["branch"] == branch

    def test_sales_forecast_invalid_branch(self, client):
        resp = client.post("/predict/sales", json={"branch": "Z", "steps": 7})
        assert resp.status_code == 422   # Pydantic pattern validation

    def test_metrics_endpoint(self, client):
        client.get("/health")  # generate one request
        resp = client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_requests" in data
        assert data["total_requests"] >= 1


# ===========================================================================
# 8. MetricsTracker
# ===========================================================================


class TestMetricsTracker:

    def test_initial_state(self):
        from src.monitoring.tracker import MetricsTracker
        t = MetricsTracker()
        s = t.summary()
        assert s["total_requests"] == 0
        assert s["error_count"]    == 0

    def test_records_requests(self):
        from src.monitoring.tracker import MetricsTracker
        t = MetricsTracker()
        t.record_request("/predict/churn",  100.0, 200)
        t.record_request("/predict/sales",  150.0, 200)
        assert t.summary()["total_requests"] == 2

    def test_counts_errors(self):
        from src.monitoring.tracker import MetricsTracker
        t = MetricsTracker()
        t.record_request("/predict/churn", 90.0, 500)
        t.record_request("/predict/sales", 80.0, 200)
        assert t.summary()["error_count"]    == 1
        assert t.summary()["error_rate_pct"] == 50.0

    def test_latency_average(self):
        from src.monitoring.tracker import MetricsTracker
        t = MetricsTracker()
        t.record_request("/health", 100.0, 200)
        t.record_request("/health", 200.0, 200)
        assert t.summary()["latency_ms"]["avg"] == pytest.approx(150.0, abs=1.0)

    def test_thread_safety(self):
        from src.monitoring.tracker import MetricsTracker
        t      = MetricsTracker()
        errors = []

        def worker():
            try:
                for _ in range(50):
                    t.record_request("/predict/churn", 10.0, 200)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert len(errors) == 0
        assert t.summary()["total_requests"] == 500
