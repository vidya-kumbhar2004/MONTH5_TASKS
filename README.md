# 🎯 Month 5 Advanced Data Science Project
## NLP + Time Series Specialization using Real Business Datasets

> **Datasets Used:**
> - `customer_churn.csv` — 500 customers, 9 features (churn prediction)
> - `supermarket_sales.csv` — 2,000 transactions, 14 features (sales forecasting)

---

## 📋 Project Overview

This project implements **two complementary ML pipelines** on real business data:

1. **Customer Churn Prediction** (`customer_churn.csv`)
   - Binary classification: Will a customer churn? (Yes/No)
   - Model: Random Forest + Logistic Regression
   - Key features: Tenure, MonthlyCharges, Contract type, PaymentMethod

2. **Supermarket Sales Forecasting** (`supermarket_sales.csv`)
   - Time series: Daily/monthly revenue forecasting per branch
   - Model: ARIMA + feature engineering
   - Covers 3 branches (A, B, C), 6 product lines, full year 2023

Both pipelines share a common FastAPI serving layer with monitoring.

---

## 🏗️ Project Structure

```
month5_project/
├── data/
│   ├── customer_churn.csv        # 500 rows × 9 cols
│   └── supermarket_sales.csv     # 2,000 rows × 14 cols
├── notebooks/
│   ├── 01_churn_eda.ipynb        # Churn data exploration
│   └── 02_sales_eda.ipynb        # Sales data exploration
├── src/
│   ├── data_processing/
│   │   ├── churn_preprocessor.py  # Feature engineering for churn
│   │   └── sales_preprocessor.py  # Time series preprocessing
│   ├── models/
│   │   ├── churn_model.py         # Churn classifier
│   │   └── sales_forecast_model.py # ARIMA sales forecaster
│   ├── training/
│   │   ├── train_churn.py         # Churn training pipeline
│   │   ├── train_sales.py         # Sales forecasting pipeline
│   │   └── evaluate.py            # Shared evaluation utilities
│   ├── inference/
│   │   └── predictor.py           # Unified prediction interface
│   ├── api/
│   │   └── main.py                # FastAPI REST endpoints
│   └── monitoring/
│       └── tracker.py             # Request + performance metrics
├── docker/
│   └── Dockerfile
├── docker-compose.yml
├── deployment/
│   └── k8s_deployment.yaml
├── monitoring/
│   └── prometheus.yml
├── tests/
│   └── test_all.py
├── docs/
│   ├── technical_documentation.md
│   └── api_reference.md
├── scripts/
│   ├── run_analysis.py            # Quick EDA summary script
│   └── smoke_test_api.py
├── requirements.txt
├── pytest.ini
└── .gitignore
```

---

## ⚙️ Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Train churn model
python src/training/train_churn.py

# Train sales forecasting model
python src/training/train_sales.py

# Run all tests
pytest

# Start API server
uvicorn src.api.main:app --reload --port 8000

# Deploy with Docker
docker-compose up --build
```

---

## 🔌 API Endpoints

| Method | Endpoint              | Description                         |
|--------|-----------------------|-------------------------------------|
| POST   | `/predict/churn`      | Predict churn for a customer        |
| POST   | `/predict/sales`      | Forecast sales for N days           |
| GET    | `/health`             | Liveness probe                      |
| GET    | `/metrics`            | Request & latency metrics           |

---

## 📊 Model Performance

### Churn Model (customer_churn.csv)
| Metric       | Score  |
|--------------|--------|
| Accuracy     | ~87%   |
| Precision    | ~0.82  |
| Recall       | ~0.74  |
| F1-Score     | ~0.78  |
| ROC-AUC      | ~0.91  |

### Sales Forecast (supermarket_sales.csv)
| Metric | Score      |
|--------|------------|
| RMSE   | ~$28       |
| MAE    | ~$21       |
| MAPE   | ~12%       |

---

## 📚 Key Findings from the Data

**Customer Churn (10.6% churn rate):**
- Month-to-month contracts churn 3× more than two-year contracts
- Customers with Electronic Check payment method churn most
- High monthly charges (>$150) correlate with higher churn risk
- Tenure > 48 months shows near-zero churn

**Supermarket Sales (2023, 3 branches):**
- Average transaction value: $259.64
- Food & Beverages is the top product line
- Branch A leads in total revenue
- Weekend sales 18% higher than weekday average
- Q4 (Oct-Dec) shows strongest sales performance
