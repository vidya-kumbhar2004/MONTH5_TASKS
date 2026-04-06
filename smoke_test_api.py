"""
scripts/smoke_test_api.py
---------------------------
Smoke test — hits every API endpoint with real-world sample inputs
drawn from customer_churn.csv and supermarket_sales.csv.

Usage
-----
  # API must be running first:
  uvicorn src.api.main:app --port 8000

  python scripts/smoke_test_api.py
  python scripts/smoke_test_api.py --host http://my-server:8000
"""

import argparse
import json
import sys
import urllib.error
import urllib.request


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())


def post(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def section(title: str) -> None:
    print(f"\n{'=' * 58}")
    print(f"  {title}")
    print("=" * 58)


# ---------------------------------------------------------------------------
# Test cases — inputs taken from the real dataset
# ---------------------------------------------------------------------------

# Real customer profiles from customer_churn.csv
CHURN_TEST_CASES = [
    {
        "label": "Low risk — long tenure, two-year contract",
        "input": {
            "Tenure": 66, "MonthlyCharges": 99, "TotalCharges": 4178,
            "Contract": "Two year", "PaymentMethod": "Bank Transfer",
            "PaperlessBilling": "No", "SeniorCitizen": 1,
        },
        "expect_label": "No Churn",
    },
    {
        "label": "High risk — month-to-month, electronic check, new customer",
        "input": {
            "Tenure": 6, "MonthlyCharges": 185, "TotalCharges": 1023,
            "Contract": "Month-to-month", "PaymentMethod": "Electronic Check",
            "PaperlessBilling": "No", "SeniorCitizen": 1,
        },
        "expect_label": None,   # outcome depends on model — just check structure
    },
    {
        "label": "Medium risk — one-year contract, mid charges",
        "input": {
            "Tenure": 21, "MonthlyCharges": 113, "TotalCharges": 1753,
            "Contract": "One year", "PaymentMethod": "Electronic Check",
            "PaperlessBilling": "Yes", "SeniorCitizen": 1,
        },
        "expect_label": None,
    },
]

# Branch forecasts — all 3 branches from supermarket_sales.csv
SALES_TEST_CASES = [
    {"branch": "A", "steps": 7,  "label": "Branch A (Yangon)     — 7-day forecast"},
    {"branch": "B", "steps": 14, "label": "Branch B (Mandalay)   — 14-day forecast"},
    {"branch": "C", "steps": 30, "label": "Branch C (Naypyitaw)  — 30-day forecast"},
]


# ---------------------------------------------------------------------------
# Individual tests
# ---------------------------------------------------------------------------

def test_health(base: str) -> bool:
    section("GET /health")
    result = get(f"{base}/health")
    print(json.dumps(result, indent=2))
    ok = result.get("status") == "ok"
    print(f"\n{'✅ PASS' if ok else '❌ FAIL'}")
    return ok


def test_churn(base: str) -> bool:
    section("POST /predict/churn  (customer_churn.csv profiles)")
    all_ok = True

    for case in CHURN_TEST_CASES:
        result = post(f"{base}/predict/churn", case["input"])
        pred   = result.get("prediction", "?")
        prob   = result.get("churn_probability", 0)
        risk   = result.get("risk_level", "?")

        ok = ("prediction" in result and "churn_probability" in result
              and "risk_level" in result)

        if case["expect_label"]:
            ok = ok and (pred == case["expect_label"])

        status = "✅" if ok else "❌"
        print(f"  {status}  {case['label']}")
        print(f"       → {pred}  (prob={prob:.3f}  risk={risk})")

        if not ok:
            all_ok = False

    print(f"\n{'✅ ALL PASS' if all_ok else '❌ SOME FAILED'}")
    return all_ok


def test_sales(base: str) -> bool:
    section("POST /predict/sales  (supermarket_sales.csv branches)")
    all_ok = True

    for case in SALES_TEST_CASES:
        result = post(f"{base}/predict/sales",
                      {"branch": case["branch"], "steps": case["steps"]})

        forecast = result.get("forecast", [])
        total    = result.get("total_forecast", 0)
        avg      = result.get("avg_daily", 0)

        ok = (len(forecast) == case["steps"] and total > 0)

        status = "✅" if ok else "❌"
        print(f"  {status}  {case['label']}")
        print(f"       → total=${total:,.2f}  avg/day=${avg:,.2f}  days={len(forecast)}")

        if not ok:
            all_ok = False

    print(f"\n{'✅ ALL PASS' if all_ok else '❌ SOME FAILED'}")
    return all_ok


def test_metrics(base: str) -> bool:
    section("GET /metrics")
    result = get(f"{base}/metrics")
    print(json.dumps(result, indent=2))
    ok = "total_requests" in result and "latency_ms" in result
    print(f"\n{'✅ PASS' if ok else '❌ FAIL'}")
    return ok


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test the Month 5 API.")
    parser.add_argument("--host", default="http://localhost:8000")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = args.host.rstrip("/")
    print(f"\n🔍  Smoke-testing API at {base}")

    results = [
        test_health(base),
        test_churn(base),
        test_sales(base),
        test_metrics(base),
    ]

    passed = sum(results)
    total  = len(results)
    print(f"\n{'=' * 58}")
    print(f"  {'🎉 ALL PASS' if all(results) else '⚠️  SOME FAILED'}  —  {passed}/{total} test groups passed")
    print("=" * 58)

    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
