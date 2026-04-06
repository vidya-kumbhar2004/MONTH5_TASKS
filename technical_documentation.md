# Technical Documentation

## Domain Overview

This project applies machine learning to two real business datasets:

1. **Customer Churn Prediction** — binary classification on `customer_churn.csv`
2. **Supermarket Sales Forecasting** — time series regression on `supermarket_sales.csv`

---

## Dataset Descriptions

### customer_churn.csv (500 rows × 9 columns)

| Column           | Type | Range / Values                              |
|------------------|------|---------------------------------------------|
| CustomerID       | str  | C00001–C00500                               |
| Tenure           | int  | 1–71 months                                 |
| MonthlyCharges   | int  | $20–$199                                    |
| TotalCharges     | int  | $159–$7,992                                 |
| Contract         | str  | Month-to-month, One year, Two year          |
| PaymentMethod    | str  | Credit Card, Electronic Check, Bank Transfer|
| PaperlessBilling | str  | Yes / No                                    |
| SeniorCitizen    | int  | 0 or 1                                      |
| Churn            | int  | 0 (stayed) or 1 (churned) ← **TARGET**      |

**Churn rate: 10.6%** (53 churners out of 500) — class imbalance handled with `class_weight='balanced'`.

### supermarket_sales.csv (2,000 rows × 14 columns)

| Column        | Type  | Notes                                          |
|---------------|-------|------------------------------------------------|
| Invoice_ID    | str   | Unique transaction ID                          |
| Branch        | str   | A (Yangon), B (Mandalay), C (Naypyitaw)        |
| Product_Line  | str   | 6 categories (Health & Beauty top by revenue)  |
| Unit_Price    | float | $10.01–$99.92                                  |
| Quantity      | int   | 1–9 items                                      |
| Total         | float | $20.37–$499.91 (avg $259.64)                   |
| Date          | str   | 2023-01-01 to 2023-12-31                       |
| Rating        | float | 4.0–10.0 (avg 6.96)                            |

**Note:** Branch C has no recorded sales on 2023-12-31. The daily aggregation pipeline handles this by zero-filling the full 365-day calendar range.

---

## Methodology

### Churn Prediction Pipeline

**1. Feature Engineering** (beyond raw columns)

| Feature           | Formula                        | Business Meaning             |
|-------------------|--------------------------------|------------------------------|
| ChargesPerMonth   | TotalCharges / Tenure          | Average spending rate        |
| HighValueCustomer | MonthlyCharges > $113 (median) | Premium customer flag        |
| LongTermCustomer  | Tenure > 48 months             | Loyalty indicator            |

**2. Encoding & Scaling**
- Categorical columns (Contract, PaymentMethod, PaperlessBilling): LabelEncoder
- Numeric columns: StandardScaler (zero mean, unit variance)

**3. Model: Random Forest Classifier**
```
n_estimators=200  max_depth=8  min_samples_leaf=5
class_weight='balanced'  random_state=42
```

**4. Training / Evaluation**
- 80 / 20 stratified split (400 train, 100 test)
- 5-fold stratified cross-validation on training set

**Actual Results on Real Data:**

| Metric       | Value  |
|--------------|--------|
| Test Accuracy | 94.0% |
| Test ROC-AUC  | 99.4% |
| CV ROC-AUC    | 0.990 ± 0.006 |
| Churn Recall  | 100% (11/11 caught) |
| Churn Precision | 64.7% |

**Top Feature Importances:**
1. Tenure — 54.6%
2. ChargesPerMonth — 25.0%
3. Contract — 5.6%
4. LongTermCustomer — 5.2%
5. TotalCharges — 4.4%

---

### Sales Forecasting Pipeline

**1. Aggregation**
- 2,000 transactions → daily revenue series (365 days per branch)
- Missing days zero-filled (Branch C misses Dec 31)

**2. Feature Engineering (Ridge Regression)**

| Feature          | Description                                   |
|------------------|-----------------------------------------------|
| lag_1d           | Revenue yesterday                             |
| lag_7d           | Revenue 7 days ago (weekly pattern)           |
| lag_14d          | Revenue 14 days ago (bi-weekly pattern)       |
| roll_mean_7d     | 7-day rolling average (smoothed trend)        |
| roll_mean_14d    | 14-day rolling average                        |
| day_of_week      | 0=Monday … 6=Sunday                           |
| month            | 1–12                                          |
| is_weekend       | 1 if Saturday or Sunday                       |

**3. Model: Ridge Regression** (one per branch, alpha=1.0)

**Actual Results (30-day holdout, Dec 2023):**

| Branch | RMSE ($) | MAE ($) | MAPE (%) |
|--------|----------|---------|----------|
| A      | 502.82   | 342.88  | 62.2%    |
| B      | 395.04   | 332.43  | 56.6%    |
| C      | 431.66   | 346.46  | 60.6%    |

**14-Day Post-2023 Forecast:**

| Branch | 7-Day Total | 14-Day Total | Daily Avg |
|--------|-------------|--------------|-----------|
| A      | $3,827      | $7,505       | $536      |
| B      | $3,450      | $6,895       | $492      |
| C      | $3,055      | $5,940       | $424      |

---

## Deployment Architecture

```
Client  ──►  FastAPI (port 8000)  ──►  ChurnPredictor  ──►  RandomForest
                    │               └►  SalesPredictor  ──►  RidgeRegression × 3
                    │
             MetricsTracker (in-process)
                    │
             Prometheus (port 9090)
```

## Scalability

- Docker multi-stage build minimises image size
- 2 Uvicorn workers for parallel request handling
- Stateless API — horizontal scale via Docker Swarm or Kubernetes
- Kubernetes manifest provided (2 replicas, resource limits defined)

## Ethical Considerations

- **Churn model**: 10:1 class imbalance addressed with `class_weight='balanced'`; without this, the model would predict "No Churn" for almost everyone and appear 89% accurate while catching zero churners
- **Sales forecast**: MAPE is high (~60%) because many days have near-zero branch sales; point forecast accuracy is reasonable in absolute dollars ($332–$343 MAE)
- **Data privacy**: CustomerID is dropped before modelling; no PII used in features

## Key Business Insights

**Customer Churn:**
- Tenure is the single strongest predictor (54.6% importance)
- Month-to-month contract customers churn at a far higher rate
- Electronic Check payment correlates with higher churn
- Customers who survive past 48 months almost never churn

**Supermarket Sales:**
- Branch B leads in total revenue ($180,822) with highest transaction count (696)
- Health & Beauty is the top product line ($96,970)
- Branch A has the highest average transaction value ($265.65)
- Total 2023 revenue: $519,280.69 across all branches
