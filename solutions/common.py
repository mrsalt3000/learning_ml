"""Общие пути и списки признаков для reference-решений."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

CHURN_NUM = [
    "age",
    "num_services",
    "monthly_fee",
    "tenure_months",
    "support_tickets_90d",
    "last_login_days_ago",
    "avg_monthly_usage_gb",
    "autopay",
    "paperless",
]
CHURN_CAT = ["city", "agent_id", "contract_type", "internet_service", "payment_method"]
CHURN_LEAK = ["cancellation_reason", "exit_survey_score", "account_closed_date"]

CREDIT_NUM = [
    "age",
    "income",
    "dependents",
    "employment_years",
    "credit_score",
    "loan_amount",
    "term_months",
    "interest_rate",
    "num_open_loans",
    "debt_to_income",
    "delinquencies_12m",
    "has_mortgage",
    "loan_to_income",
    "income_per_capita",
    "region_avg_income",
] + [f"noise_{i:02d}" for i in range(1, 13)]
CREDIT_CORE = CREDIT_NUM[:15]
CREDIT_CAT = ["region", "purpose"]

FRAUD_NUM = [
    "amount",
    "hour",
    "card_present",
    "velocity_24h",
    "days_since_last_txn",
    "device_risk_score",
    "account_age_days",
    "prior_chargebacks",
    "is_weekend",
]
FRAUD_CAT = ["merchant_category", "country"]

RFM_FEATURES = [
    "recency_days",
    "frequency_orders",
    "monetary_total",
    "avg_order_value",
    "discount_share",
    "returns_rate",
    "sessions_30d",
    "support_contacts",
    "tenure_days",
    "orders_per_month",
]

STUDENT_FEATURES = [
    "math",
    "physics",
    "programming",
    "statistics",
    "databases",
    "english",
    "history",
    "literature",
    "art",
    "pe",
    "gpa",
    "attendance_rate",
    "study_hours_week",
]


def load(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(DATA / name, **kwargs)
