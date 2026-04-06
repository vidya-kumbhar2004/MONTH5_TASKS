# API Reference

**Base URL:** `http://localhost:8000`

---

## POST `/predict/churn`

Predict whether a customer will churn using a Random Forest model trained on `customer_churn.csv`.

### Request Body

```json
{
  "Tenure": 24,
  "MonthlyCharges": 85,
  "TotalCharges": 2040,
  "Contract": "Month-to-month",
  "PaymentMethod": "Electronic Check",
  "PaperlessBilling": "Yes",
  "SeniorCitizen": 0
}
```

| Field            | Type | Required | Notes                                               |
|------------------|------|----------|-----------------------------------------------------|
| Tenure           | int  | ✅        | Months as customer (1–100)                          |
| MonthlyCharges   | int  | ✅        | Monthly bill in $ (1–500)                           |
| TotalCharges     | int  | ✅        | Cumulative charges in $                             |
| Contract         | str  | ✅        | `Month-to-month`, `One year`, or `Two year`         |
| PaymentMethod    | str  | ✅        | `Credit Card`, `Electronic Check`, `Bank Transfer`  |
| PaperlessBilling | str  | ✅        | `Yes` or `No`                                       |
| SeniorCitizen    | int  | ✅        | `0` or `1`                                          |

### Response `200 OK`

```json
{
  "prediction": "No Churn",
  "churn_probability": 0.0823,
  "risk_level": "Low",
  "input_summary": {
    "tenure_months": 24,
    "monthly_charges": 85,
    "contract_type": "Month-to-month"
  }
}
```

| Field             | Description                                    |
|-------------------|------------------------------------------------|
| prediction        | `Churn` or `No Churn`                          |
| churn_probability | Probability of churning (0.0–1.0)              |
| risk_level        | `High` (≥0.70) / `Medium` (0.40–0.69) / `Low` |
| input_summary     | Key fields echoed for confirmation             |

### Error Responses

| Code | Reason                              |
|------|-------------------------------------|
| 422  | Validation error (missing/invalid field) |
| 503  | Model not loaded                    |
| 500  | Internal prediction error           |

---

## POST `/predict/sales`

Forecast daily revenue for a supermarket branch using a Ridge Regression model trained on `supermarket_sales.csv`.

### Request Body

```json
{
  "branch": "A",
  "steps": 14
}
```

| Field  | Type | Required | Notes                          |
|--------|------|----------|--------------------------------|
| branch | str  | ✅        | `A`, `B`, or `C`               |
| steps  | int  | ❌        | Days to forecast (1–90, default 30) |

### Response `200 OK`

```json
{
  "branch": "A",
  "steps": 14,
  "forecast":  [536.12, 491.34, 603.21, "..."],
  "lower_ci":  [136.12, 91.34,  203.21, "..."],
  "upper_ci":  [936.12, 891.34, 1003.21, "..."],
  "total_forecast": 7505.20,
  "avg_daily": 536.09
}
```

| Field          | Description                                 |
|----------------|---------------------------------------------|
| branch         | Branch label                                |
| steps          | Number of days forecast                     |
| forecast       | List of daily revenue predictions ($)       |
| lower_ci       | 95% lower confidence interval (clipped ≥ 0)|
| upper_ci       | 95% upper confidence interval               |
| total_forecast | Sum of all forecast days                    |
| avg_daily      | Average daily forecasted revenue            |

**Branch facts from training data:**

| Branch | City      | 2023 Revenue | Daily Avg |
|--------|-----------|--------------|-----------|
| A      | Yangon    | $179,047.93  | $490.54   |
| B      | Mandalay  | $180,821.79  | $495.40   |
| C      | Naypyitaw | $159,410.97  | $436.74   |

---

## GET `/health`

Liveness probe for Docker and Kubernetes.

### Response `200 OK`

```json
{
  "status": "ok",
  "models": ["churn_random_forest", "sales_ridge_regression"]
}
```

Returns `503` if either model is still loading.

---

## GET `/metrics`

Aggregated request metrics for monitoring.

### Response `200 OK`

```json
{
  "uptime_seconds": 3600.0,
  "total_requests": 1248,
  "error_count": 6,
  "error_rate_pct": 0.48,
  "latency_ms": {
    "avg": 42.1,
    "p50": 38.0,
    "p95": 89.5,
    "p99": 120.3
  },
  "requests_per_endpoint": {
    "/predict/churn": 900,
    "/predict/sales": 320,
    "/health": 28
  }
}
```
