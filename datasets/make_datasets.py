"""Детерминированная генерация учебных датасетов для курса классического ML.

Все датасеты синтетические, но с заранее заложенной структурой:
- churn: умеренный дисбаланс, пропуски, high-cardinality city/agent, post-outcome leakage;
- credit_default: повторные заявки одного клиента (group leakage), временной дрейф,
  коррелированные и шумовые признаки, пропуски;
- fraud: сильный дисбаланс (0.7%) для ROC-AUC vs PR-AUC;
- customers_rfm: пять латентных сегментов и разные масштабы признаков;
- students_scores: факторная структура (STEM / humanities / language) для PCA;
- delivery_points: плотные кластеры, кольцо и шум для DBSCAN.

Запуск:  .venv/bin/python datasets/make_datasets.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TRUTH = ROOT / "_ground_truth"
SEED = 20261205


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def calibrate_intercept(z: np.ndarray, target_rate: float) -> np.ndarray:
    """Подбирает сдвиг, чтобы средняя вероятность совпала с target_rate."""
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        rate = sigmoid(z + mid).mean()
        if rate < target_rate:
            lo = mid
        else:
            hi = mid
    return z + (lo + hi) / 2.0


def truncated_normal(rng: np.random.Generator, mean, sd, low, high, size):
    values = rng.normal(mean, sd, size)
    return np.clip(values, low, high)


def make_churn(rng: np.random.Generator) -> pd.DataFrame:
    n = 12_000
    customer_id = [f"C{i:06d}" for i in range(1, n + 1)]

    tenure = np.clip(rng.gamma(2.0, 12.0, n), 0, 72).round().astype(int)

    contract = np.empty(n, dtype=object)
    young = tenure < 12
    middle = (tenure >= 12) & (tenure < 36)
    old = tenure >= 36
    contract[young] = rng.choice(
        ["month-to-month", "one_year", "two_year"], young.sum(), p=[0.75, 0.20, 0.05]
    )
    contract[middle] = rng.choice(
        ["month-to-month", "one_year", "two_year"], middle.sum(), p=[0.50, 0.30, 0.20]
    )
    contract[old] = rng.choice(
        ["month-to-month", "one_year", "two_year"], old.sum(), p=[0.30, 0.35, 0.35]
    )

    internet = rng.choice(["DSL", "Fiber", "No internet"], n, p=[0.35, 0.45, 0.20])
    num_services = rng.integers(1, 7, n)
    base_fee = np.where(internet == "Fiber", 42, np.where(internet == "DSL", 28, 18))
    monthly_fee = np.clip(
        base_fee + 7.5 * num_services + rng.normal(0, 6, n), 15, 140
    ).round(2)

    support = np.clip(
        rng.poisson(0.5 + 1.3 * (contract == "month-to-month") + 0.25 * (internet == "Fiber")),
        0,
        12,
    )
    last_login = np.clip(rng.gamma(1.3, 11.0, n), 0, 90).round().astype(int)
    autopay = rng.random(n) < 0.60
    paperless = rng.random(n) < 0.52
    payment = rng.choice(
        ["electronic_check", "credit_card", "bank_transfer", "mailed_check"],
        n,
        p=[0.25, 0.35, 0.20, 0.20],
    )

    cities = [f"City_{i:02d}" for i in range(1, 51)]
    city_weights = rng.dirichlet(np.ones(50) * 1.2)
    city = rng.choice(cities, n, p=city_weights)
    city_risk_map = {c: rng.normal(0, 1) for c in cities}
    city_risk = np.array([city_risk_map[c] for c in city])

    agents = [f"A{i:03d}" for i in range(1, 201)]
    agent = rng.choice(agents, n)
    agent_risk_map = {a: rng.normal(0, 1) for a in agents}
    agent_risk = np.array([agent_risk_map[a] for a in agent])

    age = truncated_normal(rng, 42, 14, 18, 85, n).round().astype(int)

    usage_mean = np.where(
        internet == "Fiber", 330, np.where(internet == "DSL", 110, 1.5)
    )
    usage = rng.gamma(shape=2.2, scale=usage_mean / 2.2)
    usage = np.clip(usage, 0, 900).round(1)
    usage_missing = rng.random(n) < 0.08
    usage[usage_missing] = np.nan

    z = (
        -1.8
        + 1.15 * (contract == "month-to-month")
        + 0.35 * (contract == "one_year")
        + 0.55 * (internet == "Fiber")
        + 0.45 * (payment == "electronic_check")
        - 0.050 * tenure
        + 0.32 * support
        + 0.040 * last_login
        + 0.35 * (~autopay)
        + 0.018 * (monthly_fee - 55)
        + 0.65 * ((contract == "month-to-month") & (support >= 2))
        + 0.50 * ((internet == "Fiber") & (monthly_fee > 75))
        + 0.22 * city_risk
        + 0.18 * agent_risk
        + rng.normal(0, 0.35, n)
    )
    z = calibrate_intercept(z, 0.22)
    churn = (rng.random(n) < sigmoid(z)).astype(int)

    reason_pool = np.array(["price", "support", "moved", "competitor", "other"])
    reason = rng.choice(reason_pool, n, p=[0.34, 0.24, 0.12, 0.20, 0.10])
    reason = np.where(
        (churn == 1) & (rng.random(n) < 0.98),
        reason,
        np.where((churn == 0) & (rng.random(n) < 0.015), reason, None),
    )
    survey = rng.integers(1, 6, n).astype(float)
    survey = np.where(
        (churn == 1) & (rng.random(n) < 0.95),
        survey,
        np.where((churn == 0) & (rng.random(n) < 0.03), survey, np.nan),
    )

    today = pd.Timestamp("2025-01-01")
    signup = today - pd.to_timedelta(tenure * 30 + rng.integers(0, 30, n), unit="D")
    closed = signup + pd.to_timedelta(tenure * 30 + rng.integers(0, 45, n), unit="D")
    closed = np.where(churn == 1, closed.strftime("%Y-%m-%d"), None)

    payment_missing = rng.random(n) < 0.03
    payment = np.where(payment_missing, None, payment)
    age = np.where(rng.random(n) < 0.02, np.nan, age)

    return pd.DataFrame(
        {
            "customer_id": customer_id,
            "signup_date": signup.strftime("%Y-%m-%d"),
            "age": age,
            "city": city,
            "agent_id": agent,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": payment,
            "num_services": num_services,
            "monthly_fee": monthly_fee,
            "tenure_months": tenure,
            "support_tickets_90d": support,
            "last_login_days_ago": last_login,
            "avg_monthly_usage_gb": usage,
            "autopay": autopay.astype(int),
            "paperless": paperless.astype(int),
            "cancellation_reason": reason,
            "exit_survey_score": survey,
            "account_closed_date": closed,
            "churned": churn,
        }
    )


def make_credit_default(rng: np.random.Generator) -> pd.DataFrame:
    n_clients = 7_000
    n = 20_000
    client_ids = np.array([f"CL{i:05d}" for i in range(1, n_clients + 1)])

    client_risk = rng.normal(0, 0.75, n_clients)
    age = truncated_normal(rng, 38, 12, 18, 75, n_clients).round().astype(int)
    income = np.clip(np.exp(rng.normal(10.7, 0.55, n_clients)), 15_000, 400_000).round(0)
    employment = np.clip(rng.gamma(2.0, 4.0, n_clients), 0, 40).round(1)
    credit_score = np.clip(
        680 - 28 * client_risk + 7 * (employment - 8) + rng.normal(0, 45, n_clients),
        300,
        850,
    ).round(0)
    regions = np.array([f"R{i:02d}" for i in range(1, 11)])
    region = rng.choice(regions, n_clients, p=[0.18, 0.15, 0.13, 0.11, 0.10, 0.09, 0.08, 0.07, 0.05, 0.04])
    region_income = {
        "R01": 78_000, "R02": 64_000, "R03": 55_000, "R04": 49_000, "R05": 45_000,
        "R06": 42_000, "R07": 39_000, "R08": 36_000, "R09": 33_000, "R10": 30_000,
    }
    has_mortgage = (rng.random(n_clients) < sigmoid(-0.4 + 0.09 * (age - 35))).astype(int)
    dependents = rng.integers(0, 5, n_clients)

    # повторные заявки: у части клиентов их несколько
    client_idx = rng.integers(0, n_clients, n)
    app_date = pd.Timestamp("2022-01-01") + pd.to_timedelta(
        rng.integers(0, 1096, n), unit="D"
    )

    c_risk = client_risk[client_idx]
    c_income = income[client_idx]
    c_age = age[client_idx]
    c_employment = employment[client_idx]
    c_score = np.clip(
        credit_score[client_idx] + rng.normal(0, 12, n), 300, 850
    )
    c_region = region[client_idx]
    c_mortgage = has_mortgage[client_idx]
    c_dependents = dependents[client_idx]

    term = rng.choice([6, 12, 24, 36, 48, 60], n, p=[0.06, 0.18, 0.25, 0.25, 0.14, 0.12])
    loan_amount = np.clip(
        np.exp(rng.normal(12.0, 0.65, n)) * (0.6 + c_income / 180_000),
        10_000,
        2_000_000,
    ).round(0)
    dti = np.clip(
        rng.normal(0.30 + 0.10 * c_risk + 0.09 * (c_score < 620), 0.12, n),
        0.02,
        0.95,
    )
    num_open_loans = np.clip(
        rng.poisson(np.maximum(1.4 + 1.1 * c_risk + 0.4 * (c_score < 620), 0.02)), 0, 9
    )
    interest_rate = np.clip(
        8.5
        + 0.045 * (700 - c_score)
        + 0.11 * term / 6
        + 5.5 * dti
        + 1.8 * c_risk
        + rng.normal(0, 1.4, n),
        6,
        38,
    ).round(2)
    purpose = rng.choice(
        ["debt_consolidation", "car", "repair", "vacation", "education", "business"],
        n,
        p=[0.31, 0.22, 0.16, 0.12, 0.10, 0.09],
    )
    delinquencies = np.clip(
        rng.poisson(np.maximum(0.18 + 0.55 * c_risk + 0.35 * (c_score < 600), 0.02)), 0, 7
    )
    loan_to_income = loan_amount / c_income

    employment_missing = rng.random(n) < 0.06
    dti_missing = rng.random(n) < 0.03
    income_missing = rng.random(n) < 0.04
    c_employment = np.where(employment_missing, np.nan, c_employment)
    dti = np.where(dti_missing, np.nan, dti)
    c_income_out = np.where(income_missing, np.nan, c_income)

    year = app_date.year.to_numpy()
    z = (
        -3.9
        + 1.55 * (c_score < 600)
        + 0.80 * ((c_score >= 600) & (c_score < 680))
        + 2.20 * (np.nan_to_num(dti, nan=0.3) - 0.30)
        + 0.42 * delinquencies
        + 0.24 * num_open_loans
        + 0.11 * (interest_rate - 15)
        + 0.70 * (purpose == "debt_consolidation")
        + 0.45 * (purpose == "vacation")
        + 0.35 * (purpose == "business")
        + 0.90 * c_risk
        + 0.20 * (year - 2022)
        - 0.030 * np.nan_to_num(c_employment, nan=8)
        - 0.50 * c_mortgage
        + 0.85 * (loan_to_income > 0.45)
        + 0.55 * (c_income < 50_000)
        + rng.normal(0, 0.35, n)
    )
    z = calibrate_intercept(z, 0.10)
    default = (rng.random(n) < sigmoid(z)).astype(int)
    client_default_rate = (
        pd.DataFrame({"client_id": client_ids[client_idx], "target": default})
        .groupby("client_id")["target"]
        .transform("mean")
        .to_numpy()
    )

    frame = pd.DataFrame(
        {
            "application_id": [f"AP{i:06d}" for i in range(1, n + 1)],
            "client_id": client_ids[client_idx],
            "application_date": app_date.strftime("%Y-%m-%d"),
            "age": c_age,
            "region": c_region,
            "income": c_income_out,
            "dependents": c_dependents,
            "employment_years": c_employment,
            "credit_score": c_score.round(0),
            "loan_amount": loan_amount,
            "term_months": term,
            "interest_rate": interest_rate,
            "purpose": purpose,
            "num_open_loans": num_open_loans,
            "debt_to_income": dti.round(3),
            "delinquencies_12m": delinquencies,
            "has_mortgage": c_mortgage,
            "loan_to_income": loan_to_income.round(3),
            "income_per_capita": (pd.Series(c_income_out) / (c_dependents + 1)).round(0),
            "region_avg_income": [region_income[r] for r in c_region],
            "noise_01": rng.normal(0, 1, n).round(3),
            "noise_02": rng.normal(0, 1, n).round(3),
            "noise_03": rng.normal(0, 1, n).round(3),
            "noise_04": rng.normal(0, 1, n).round(3),
            "noise_05": rng.normal(0, 1, n).round(3),
            "noise_06": rng.normal(0, 1, n).round(3),
            "noise_07": rng.normal(0, 1, n).round(3),
            "noise_08": rng.normal(0, 1, n).round(3),
            "noise_09": rng.normal(0, 1, n).round(3),
            "noise_10": rng.normal(0, 1, n).round(3),
            "noise_11": rng.normal(0, 1, n).round(3),
            "noise_12": rng.normal(0, 1, n).round(3),
            "client_default_rate": client_default_rate.round(3),
            "defaulted": default,
        }
    )
    return frame.sort_values("application_date").reset_index(drop=True)


def make_fraud(rng: np.random.Generator) -> pd.DataFrame:
    n = 50_000
    amount = np.clip(np.exp(rng.normal(7.3, 0.9, n)), 50, 20_000).round(2)
    hour = rng.integers(0, 24, n)
    merchant = rng.choice(
        ["grocery", "electronics", "travel", "fashion", "digital", "fuel", "pharmacy", "restaurants"],
        n,
        p=[0.22, 0.13, 0.09, 0.14, 0.12, 0.12, 0.08, 0.10],
    )
    country = rng.choice(
        ["RU", "KZ", "BY", "TR", "AE", "CN", "US", "DE", "FR", "GB", "CY", "NG", "VN", "BR", "IN"],
        n,
        p=[0.40, 0.10, 0.07, 0.06, 0.05, 0.06, 0.07, 0.04, 0.03, 0.03, 0.03, 0.02, 0.02, 0.01, 0.01],
    )
    high_risk_country = np.isin(country, ["CY", "NG", "VN", "BR", "IN"])
    card_present = (rng.random(n) < 0.62).astype(int)
    velocity = np.clip(rng.poisson(1.4, n), 0, 25)
    days_since_last = np.clip(rng.gamma(1.2, 8.0, n), 0, 120).round().astype(int)
    device_risk = np.clip(rng.beta(1.6, 5.0, n), 0, 1)
    device_missing = rng.random(n) < 0.05
    account_age = np.clip(rng.gamma(2.0, 420.0, n), 0, 4000).round().astype(int)
    prior_chargebacks = np.clip(rng.poisson(0.08, n), 0, 6)
    is_weekend = (rng.random(n) < 0.30).astype(int)

    z = (
        -8.0
        + 6.00 * device_risk
        + 0.40 * velocity
        + 3.00 * (1 - card_present)
        + 2.00 * (hour < 6)
        + 2.50 * high_risk_country
        + 1.20 * (amount > 700)
        + 1.60 * (account_age < 90)
        + 1.20 * prior_chargebacks
        + 0.45 * is_weekend
        + rng.normal(0, 0.30, n)
    )
    z = calibrate_intercept(z, 0.007)
    fraud = (rng.random(n) < sigmoid(z)).astype(int)

    device_risk_out = np.where(device_missing, np.nan, device_risk.round(3))
    ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(
        rng.integers(0, 365 * 24 * 60, n), unit="m"
    )
    return pd.DataFrame(
        {
            "transaction_id": [f"TX{i:07d}" for i in range(1, n + 1)],
            "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
            "amount": amount,
            "hour": hour,
            "merchant_category": merchant,
            "country": country,
            "card_present": card_present,
            "velocity_24h": velocity,
            "days_since_last_txn": days_since_last,
            "device_risk_score": device_risk_out,
            "account_age_days": account_age,
            "prior_chargebacks": prior_chargebacks,
            "is_weekend": is_weekend,
            "fraud": fraud,
        }
    ).sort_values("timestamp").reset_index(drop=True)


def make_customers_rfm(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = 4_000
    segment_names = [
        "loyal_high_value",
        "discount_hunters",
        "new_one_timers",
        "at_risk_formerly_active",
        "whales",
    ]
    probs = [0.22, 0.19, 0.25, 0.20, 0.14]
    seg = rng.choice(len(segment_names), n, p=probs)

    recency = np.zeros(n)
    frequency = np.zeros(n)
    monetary = np.zeros(n)
    discount = np.zeros(n)
    returns = np.zeros(n)
    sessions = np.zeros(n)
    support = np.zeros(n)
    tenure = np.zeros(n)

    def fill(mask, rng, rec, freq, mon, disc, ret, sess, sup, ten):
        k = mask.sum()
        recency[mask] = truncated_normal(rng, *rec, k)
        frequency[mask] = np.clip(rng.normal(*freq, k), 1, 120)
        monetary[mask] = np.clip(rng.lognormal(*mon, k), 500, 2_000_000)
        discount[mask] = np.clip(rng.beta(*disc, k), 0, 1)
        returns[mask] = np.clip(rng.beta(*ret, k), 0, 1)
        sessions[mask] = np.clip(rng.normal(*sess, k), 0, 80)
        support[mask] = np.clip(rng.poisson(*sup, k), 0, 12)
        tenure[mask] = np.clip(rng.normal(*ten, k), 20, 2500)

    fill(seg == 0, rng, (35, 18, 5, 80), (30, 10), (11.2, 0.45), (2.0, 8.0), (1.5, 9.0),
         (18, 6), (1.0,), (900, 300))
    fill(seg == 1, rng, (65, 35, 5, 180), (14, 5), (10.2, 0.5), (6.0, 2.0), (3.0, 4.0),
         (9, 4), (0.8,), (600, 250))
    fill(seg == 2, rng, (45, 30, 2, 150), (1.8, 0.8), (8.4, 0.6), (2.0, 5.0), (1.5, 6.0),
         (3, 2), (0.3,), (90, 60))
    fill(seg == 3, rng, (240, 55, 120, 360), (11, 5), (10.4, 0.5), (3.0, 6.0), (2.5, 5.0),
         (2, 2), (3.5,), (1000, 350))
    fill(seg == 4, rng, (25, 15, 3, 80), (18, 7), (12.3, 0.5), (1.5, 9.0), (1.0, 12.0),
         (26, 8), (1.2,), (800, 300))

    # небольшое число выбросов, чтобы проверить устойчивость масштабирования
    outliers = rng.choice(n, 18, replace=False)
    monetary[outliers] *= rng.uniform(2.5, 5.0, outliers.size)
    frequency[outliers] = np.maximum(frequency[outliers], 40)

    frequency = np.maximum(1, frequency.round()).astype(int)
    recency = np.clip(recency.round(), 1, 365).astype(int)
    monetary = monetary.round(2)
    tenure = tenure.round().astype(int)
    sessions = sessions.round().astype(int)
    support = support.round().astype(int)

    avg_order = monetary / frequency
    orders_per_month = frequency / np.maximum(tenure / 30.0, 1.0)
    df = pd.DataFrame(
        {
            "customer_id": [f"U{i:05d}" for i in range(1, n + 1)],
            "recency_days": recency,
            "frequency_orders": frequency,
            "monetary_total": monetary,
            "avg_order_value": avg_order.round(2),
            "discount_share": discount.round(3),
            "returns_rate": returns.round(3),
            "sessions_30d": sessions,
            "support_contacts": support,
            "tenure_days": tenure,
            "orders_per_month": orders_per_month.round(3),
            "city": rng.choice([f"City_{i:02d}" for i in range(1, 21)], n),
            "channel": rng.choice(["web", "mobile", "offline"], n, p=[0.45, 0.40, 0.15]),
        }
    )
    truth = pd.DataFrame({"customer_id": df["customer_id"], "true_segment": [segment_names[s] for s in seg]})
    return df, truth


def make_students(rng: np.random.Generator) -> pd.DataFrame:
    n = 1_500
    stem = rng.normal(0, 1, n)
    humanities = rng.normal(0, 1, n)
    language = rng.normal(0, 1, n)
    diligence = rng.normal(0, 1, n)

    def score(base, a, b, c, sd):
        return np.clip(base + a * stem + b * humanities + c * language + rng.normal(0, sd, n), 0, 100)

    data = {
        "math": score(55, 14, 0, 0, 6),
        "physics": score(52, 13, 0, 0, 7),
        "programming": score(58, 12, 0, 0, 7),
        "statistics": score(56, 11, 0, 0, 6),
        "databases": score(57, 10, 0, 0, 7),
        "english": score(55, 0, 0, 14, 7),
        "history": score(54, 0, 12, 0, 7),
        "literature": score(53, 0, 13, 3, 7),
        "art": score(52, 0, 11, 0, 8),
        "pe": np.clip(60 + 6 * diligence + rng.normal(0, 11, n), 0, 100),
        "gpa": np.clip(2.6 + 0.32 * (stem + humanities) / 2 + 0.15 * language + rng.normal(0, 0.35, n), 0, 4),
        "attendance_rate": np.clip(0.78 + 0.08 * diligence + rng.normal(0, 0.07, n), 0, 1),
        "study_hours_week": np.clip(11 + 4.2 * diligence + rng.normal(0, 4, n), 0, 45),
    }
    df = pd.DataFrame({k: np.round(v, 2) for k, v in data.items()})

    # 2% пропусков в части предметов
    for col in ["statistics", "english", "art"]:
        df.loc[rng.random(n) < 0.02, col] = np.nan

    # 20 явных выбросов: «пустые» или «идеальные» профили
    outliers = rng.choice(n, 20, replace=False)
    for idx in outliers[:10]:
        df.loc[idx, ["math", "physics", "programming", "statistics", "databases"]] = 0
    for idx in outliers[10:]:
        df.loc[idx, ["math", "physics", "programming", "statistics", "databases"]] = 100

    diff = stem - humanities
    track = np.where(diff > 0.55, "STEM", np.where(diff < -0.55, "Humanities", "Mixed"))
    flip = rng.random(n) < 0.10
    track[flip] = rng.choice(["STEM", "Humanities", "Mixed"], flip.sum())

    df.insert(0, "student_id", [f"S{i:05d}" for i in range(1, n + 1)])
    df["group"] = rng.choice([f"G{i:02d}" for i in range(1, 31)], n)
    df["track"] = track
    return df


def make_delivery(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    blobs = [
        (3.0, 3.0, 0.95, 460),
        (17.0, 3.0, 1.10, 460),
        (3.0, 17.0, 1.00, 460),
        (17.0, 17.0, 1.15, 460),
    ]
    xs, ys, labels = [], [], []
    for label, (cx, cy, sd, count) in enumerate(blobs):
        xs.append(rng.normal(cx, sd, count))
        ys.append(rng.normal(cy, sd, count))
        labels.append(np.full(count, label))

    ring_n = 500
    theta = rng.uniform(0, 2 * np.pi, ring_n)
    radius = 5.5 + rng.normal(0, 0.22, ring_n)
    xs.append(10 + radius * np.cos(theta))
    ys.append(10 + radius * np.sin(theta))
    labels.append(np.full(ring_n, 4))

    noise_n = 100
    xs.append(rng.uniform(0, 20, noise_n))
    ys.append(rng.uniform(0, 20, noise_n))
    labels.append(np.full(noise_n, -1))

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    label = np.concatenate(labels)
    distance = np.sqrt((x - 10) ** 2 + (y - 10) ** 2)
    df = pd.DataFrame(
        {
            "point_id": [f"P{i:05d}" for i in range(1, x.size + 1)],
            "x_km": np.round(x, 3),
            "y_km": np.round(y, 3),
            "avg_order_value": np.round(np.exp(rng.normal(7.2, 0.45, x.size)), 2),
            "delivery_time_min": np.round(np.clip(13 + 0.9 * distance + rng.normal(0, 6, x.size), 8, 90), 1),
        }
    )
    truth = pd.DataFrame({"point_id": df["point_id"], "true_cluster": label})
    return df.sample(frac=1.0, random_state=SEED).reset_index(drop=True), truth


def make_lifecycle(rng: np.random.Generator) -> pd.DataFrame:
    """Поток заявок на 16 недель: offline train, shadow, canary, A/B, drift."""
    weeks = 16
    per_week = 2_000
    n = weeks * per_week
    week = np.repeat(np.arange(1, weeks + 1), per_week)

    start = pd.Timestamp("2025-01-06")
    request_ts = (
        start
        + pd.to_timedelta((week - 1) * 7 + rng.integers(0, 7, n), unit="D")
        + pd.to_timedelta(rng.integers(0, 24 * 60, n), unit="m")
    )

    tenure = np.clip(rng.gamma(2.0, 12.0, n), 0, 72).round().astype(int)
    contract = rng.choice(
        ["month-to-month", "one_year", "two_year"], n, p=[0.56, 0.24, 0.20]
    )
    internet = rng.choice(["DSL", "Fiber", "No internet"], n, p=[0.35, 0.45, 0.20])
    payment = rng.choice(
        ["electronic_check", "credit_card", "bank_transfer", "mailed_check"],
        n,
        p=[0.25, 0.35, 0.20, 0.20],
    )
    num_services = rng.integers(1, 7, n)
    base_fee = np.where(internet == "Fiber", 42, np.where(internet == "DSL", 28, 18))
    fee = np.clip(base_fee + 7.5 * num_services + rng.normal(0, 6, n), 15, 140)
    support = np.clip(rng.poisson(0.5 + 1.3 * (contract == "month-to-month")), 0, 12)
    last_login = np.clip(rng.gamma(1.3, 11.0, n), 0, 90).round().astype(int)
    autopay = rng.random(n) < 0.60
    segment = rng.choice(["consumer", "smb"], n, p=[0.70, 0.30])

    # ── data drift: недели 11–13, распределения support/fee уезжают,
    #    зависимость y от x остаётся прежней
    drift_window = (week >= 11) & (week <= 13)
    support = np.where(drift_window, support + rng.poisson(1.1, n), support)
    support = np.clip(support, 0, 20)
    fee = np.where(drift_window, fee * 1.18, fee)
    fee = np.clip(fee, 15, 180)
    # ── concept drift: с недели 14 меняются коэффициенты, признаки — базовые

    m2m = contract == "month-to-month"
    one_year = contract == "one_year"
    fiber = internet == "Fiber"
    electronic = payment == "electronic_check"
    smb = segment == "smb"

    z_base = (
        -1.8
        + 1.00 * m2m
        + 0.25 * one_year
        + 0.55 * fiber
        + 0.45 * electronic
        - 0.050 * tenure
        + 0.32 * support
        + 0.040 * last_login
        + 0.018 * (fee - 60)
        + 0.35 * (~autopay)
        + 0.15 * smb
    )
    z_concept = (
        -1.8
        - 1.20 * m2m
        + 0.30 * one_year
        + 0.55 * fiber
        + 0.45 * electronic
        - 0.040 * tenure
        + 0.90 * support
        - 0.080 * last_login
        + 0.080 * (fee - 60)
        + 0.35 * (~autopay)
        + 0.15 * smb
    )
    z = np.where(week >= 14, z_concept, z_base)
    z = calibrate_intercept(z, 0.20)
    churn = (rng.random(n) < sigmoid(z)).astype(int)

    # ── offline/online несогласованность: в shadow-неделях 9–10
    #    пайплайн логирует monthly_fee в тысячах вместо рублей
    fee_logged = fee.copy()
    fee_logged[(week >= 9) & (week <= 10)] = fee[(week >= 9) & (week <= 10)] / 1000.0

    # ── post-outcome leak: exit survey есть только в offline-периоде и только
    #    у ушедших; в online его нет вообще
    survey = rng.integers(1, 6, n).astype(float)
    exit_survey = np.where((week <= 8) & (churn == 1), survey, np.nan)

    split = np.select(
        [week <= 6, week <= 8, week <= 10, week <= 12, week <= 14],
        ["train", "validation", "shadow", "canary", "ab"],
        default="monitor",
    )

    group = np.full(n, "none", dtype=object)
    shadow = split == "shadow"
    canary = split == "canary"
    ab = split == "ab"
    group[shadow] = "challenger"
    group[canary] = rng.choice(["champion", "challenger"], canary.sum(), p=[0.90, 0.10])
    group[ab] = rng.choice(["champion", "challenger"], ab.sum(), p=[0.50, 0.50])
    group[split == "monitor"] = "champion"
    served = np.where(shadow, 0, 1)

    traffic_pct = np.select(
        [shadow, canary, ab],
        [0, 10, 50],
        default=100,
    )

    champion_latency = rng.lognormal(3.50, 0.22, n)
    challenger_latency = rng.lognormal(4.00, 0.25, n)
    latency = np.where(group == "challenger", challenger_latency, champion_latency)
    latency_spike = (
        canary
        & (week == 12)
        & (group == "challenger")
        & (rng.random(n) < 0.03)
    )
    latency[latency_spike] = rng.uniform(600, 1200, latency_spike.sum())

    error = (rng.random(n) < np.where(group == "challenger", 0.004, 0.0015)).astype(int)
    canary_bug = (
        canary
        & (week == 12)
        & (group == "challenger")
        & (rng.random(n) < 0.04)
    )
    error[canary_bug] = 1

    label_available_week = week + 2
    label_available = (label_available_week <= 16).astype(int)

    return pd.DataFrame(
        {
            "request_id": [f"L{i:06d}" for i in range(1, n + 1)],
            "request_ts": request_ts.strftime("%Y-%m-%d %H:%M"),
            "week": week,
            "split": split,
            "group": group,
            "served": served,
            "traffic_pct": traffic_pct,
            "tenure_months": tenure,
            "monthly_fee": fee.round(2),
            "monthly_fee_logged": fee_logged.round(4),
            "support_tickets_90d": support.astype(int),
            "last_login_days_ago": last_login,
            "num_services": num_services,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": payment,
            "autopay": autopay.astype(int),
            "segment": segment,
            "exit_survey_score": exit_survey,
            "latency_ms": latency.round(1),
            "error": error,
            "label_available_week": label_available_week,
            "label_available": label_available,
            "churn": churn,
        }
    ).sort_values("request_ts").reset_index(drop=True)


def main() -> None:
    TRUTH.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    churn = make_churn(rng)
    churn.to_csv(ROOT / "churn.csv", index=False)

    credit = make_credit_default(rng)
    credit.to_csv(ROOT / "credit_default.csv", index=False)

    fraud = make_fraud(rng)
    fraud.to_csv(ROOT / "fraud.csv", index=False)

    rfm, rfm_truth = make_customers_rfm(rng)
    rfm.to_csv(ROOT / "customers_rfm.csv", index=False)
    rfm_truth.to_csv(TRUTH / "rfm_segments.csv", index=False)

    students = make_students(rng)
    students.to_csv(ROOT / "students_scores.csv", index=False)

    delivery, delivery_truth = make_delivery(rng)
    delivery.to_csv(ROOT / "delivery_points.csv", index=False)
    delivery_truth.to_csv(TRUTH / "delivery_clusters.csv", index=False)

    lifecycle = make_lifecycle(np.random.default_rng(SEED + 1))
    lifecycle.to_csv(ROOT / "lifecycle_stream.csv", index=False)

    summary = {
        "churn": (len(churn), round(churn["churned"].mean(), 4)),
        "credit_default": (len(credit), round(credit["defaulted"].mean(), 4)),
        "fraud": (len(fraud), round(fraud["fraud"].mean(), 4)),
        "customers_rfm": (len(rfm), "unsupervised"),
        "students_scores": (len(students), "unsupervised + track"),
        "delivery_points": (len(delivery), "unsupervised"),
        "lifecycle_stream": (len(lifecycle), round(lifecycle["churn"].mean(), 4)),
    }
    print("Датасеты записаны:")
    for name, (rows, target) in summary.items():
        print(f"  {name:16} rows={rows:6}  target_rate/type={target}")


if __name__ == "__main__":
    main()
