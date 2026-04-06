"""
src/api/main.py
-----------------
FastAPI application serving both ML models.

Endpoints
---------
  POST /predict/churn   — Predict customer churn
  POST /predict/sales   — Forecast branch sales
  GET  /health          — Liveness probe
  GET  /metrics         — Request + latency metrics
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.inference.predictor import ChurnPredictor, SalesPredictor
from src.monitoring.tracker import MetricsTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state (initialised once at startup)
# ---------------------------------------------------------------------------

churn_predictor:  ChurnPredictor | None  = None
sales_predictor:  SalesPredictor | None  = None
metrics:          MetricsTracker | None  = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models once at startup; release on shutdown."""
    global churn_predictor, sales_predictor, metrics
    logger.info("Loading models…")
    churn_predictor = ChurnPredictor()
    sales_predictor = SalesPredictor()
    metrics         = MetricsTracker()
    logger.info("API ready — both models loaded.")
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Month 5 Data Science API",
    description=(
        "Two ML models on real business data:\n"
        "- Customer Churn Prediction (customer_churn.csv)\n"
        "- Supermarket Sales Forecasting (supermarket_sales.csv)"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ChurnRequest(BaseModel):
    """Customer features matching customer_churn.csv columns."""
    Tenure:           int   = Field(..., ge=1,   le=100,  example=24)
    MonthlyCharges:   int   = Field(..., ge=1,   le=500,  example=85)
    TotalCharges:     int   = Field(..., ge=1,             example=2040)
    Contract:         str   = Field(..., example="Month-to-month")
    PaymentMethod:    str   = Field(..., example="Electronic Check")
    PaperlessBilling: str   = Field(..., example="Yes")
    SeniorCitizen:    int   = Field(..., ge=0,   le=1,    example=0)


class SalesRequest(BaseModel):
    """Sales forecast request."""
    branch: str = Field(..., pattern="^[ABC]$", example="A")
    steps:  int = Field(default=30, ge=1, le=90, example=30)


# ---------------------------------------------------------------------------
# Middleware — timing
# ---------------------------------------------------------------------------


@app.middleware("http")
async def record_timing(request: Request, call_next):
    start    = time.perf_counter()
    response = await call_next(request)
    latency  = (time.perf_counter() - start) * 1000

    if metrics:
        metrics.record_request(
            endpoint=request.url.path,
            latency_ms=latency,
            status_code=response.status_code,
        )
    response.headers["X-Latency-Ms"] = f"{latency:.1f}"
    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/predict/churn", tags=["Churn"])
async def predict_churn(body: ChurnRequest):
    """
    Predict whether a customer will churn.

    Uses a Random Forest model trained on customer_churn.csv.
    Returns prediction, churn probability (0–1), and risk level.
    """
    if churn_predictor is None:
        raise HTTPException(503, "Churn model not loaded.")

    try:
        result = churn_predictor.predict(body.model_dump())
    except Exception as exc:
        logger.exception("Churn prediction error: %s", exc)
        raise HTTPException(500, "Prediction failed.")

    return result


@app.post("/predict/sales", tags=["Sales"])
async def predict_sales(body: SalesRequest):
    """
    Forecast daily revenue for a supermarket branch.

    Uses an ARIMA model trained on supermarket_sales.csv.
    Returns day-by-day forecast with 95% confidence intervals.
    """
    if sales_predictor is None:
        raise HTTPException(503, "Sales model not loaded.")

    try:
        result = sales_predictor.predict(branch=body.branch, steps=body.steps)
    except Exception as exc:
        logger.exception("Sales forecast error: %s", exc)
        raise HTTPException(500, "Forecast failed.")

    return result


@app.get("/health", tags=["Operations"])
async def health():
    """Returns 200 when both models are loaded and ready."""
    if churn_predictor is None or sales_predictor is None:
        raise HTTPException(503, "Models not ready.")
    return {
        "status": "ok",
        "models": ["churn_random_forest", "sales_arima"],
    }


@app.get("/metrics", tags=["Operations"])
async def get_metrics():
    """Aggregated latency, request count, and error rate."""
    if metrics is None:
        raise HTTPException(503, "Metrics not available.")
    return metrics.summary()
