"""Общие помощники для задач жизненного цикла модели (M5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lightgbm as lgb

from common import load

LIFECYCLE_NUM = [
    "tenure_months",
    "monthly_fee",
    "support_tickets_90d",
    "last_login_days_ago",
    "num_services",
    "autopay",
]
LIFECYCLE_CAT = ["contract_type", "internet_service", "payment_method", "segment"]
LIFECYCLE_LEGACY = ["tenure_months", "contract_type", "support_tickets_90d"]
LIFECYCLE_LEAK = ["exit_survey_score"]
LIFECYCLE_ALL = LIFECYCLE_NUM + LIFECYCLE_CAT


def load_lifecycle() -> pd.DataFrame:
    return load("lifecycle_stream.csv", parse_dates=["request_ts"])


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = [column for column in features if column in LIFECYCLE_NUM + LIFECYCLE_LEAK]
    categorical = [column for column in features if column in LIFECYCLE_CAT]
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ]
    )


def fit_logistic(
    frame: pd.DataFrame, train_mask: pd.Series, features: list[str]
) -> Pipeline:
    model = Pipeline(
        [
            ("preprocess", make_preprocessor(features)),
            ("model", LogisticRegression(max_iter=5000)),
        ]
    )
    model.fit(frame.loc[train_mask, features], frame.loc[train_mask, "churn"])
    return model


def score_logistic(
    model: Pipeline, frame: pd.DataFrame, mask: pd.Series, features: list[str]
) -> np.ndarray:
    return model.predict_proba(frame.loc[mask, features])[:, 1]


def fit_lightgbm(
    frame: pd.DataFrame,
    train_mask: pd.Series,
    features: list[str],
    *,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    num_leaves: int = 15,
    min_child_samples: int = 30,
) -> lgb.LGBMClassifier:
    data = frame.loc[train_mask, features].copy()
    for column in features:
        if column in LIFECYCLE_CAT:
            data[column] = data[column].astype("category")
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        random_state=42,
        verbose=-1,
        n_jobs=2,
    )
    model.fit(data, frame.loc[train_mask, "churn"])
    return model


def score_lightgbm(
    model: lgb.LGBMClassifier, frame: pd.DataFrame, mask: pd.Series, features: list[str]
) -> np.ndarray:
    data = frame.loc[mask, features].copy()
    for column in features:
        if column in LIFECYCLE_CAT:
            data[column] = data[column].astype("category")
    return model.predict_proba(data)[:, 1]


def metrics_at(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    threshold: float = 0.5,
    fn_cost: float = 5000,
    fp_cost: float = 200,
) -> dict:
    y_true = np.asarray(y_true)
    predicted = proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted).ravel()
    return {
        "auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "cost": float(fn * fn_cost + fp * fp_cost),
        "fn": int(fn),
        "fp": int(fp),
        "tp": int(tp),
    }


def psi(base: np.ndarray | pd.Series, current: np.ndarray | pd.Series, bins: int = 10) -> float:
    base = np.asarray(base)
    current = np.asarray(current)
    breaks = np.quantile(base, np.linspace(0, 1, bins + 1))
    breaks[0] -= 1e-9
    breaks[-1] += 1e-9
    base_share = np.histogram(base, bins=breaks)[0] / len(base)
    current_share = np.histogram(current, bins=breaks)[0] / len(current)
    base_share = np.clip(base_share, 1e-6, None)
    current_share = np.clip(current_share, 1e-6, None)
    return float(np.sum((current_share - base_share) * np.log(current_share / base_share)))


def bootstrap_auc_diff(
    y_true: pd.Series | np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Возвращает mean, 2.5% и 97.5% для AUC(b) - AUC(a)."""
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_boot):
        index = rng.integers(0, len(y_true), len(y_true))
        differences.append(
            roc_auc_score(y_true[index], proba_b[index])
            - roc_auc_score(y_true[index], proba_a[index])
        )
    return (
        float(np.mean(differences)),
        float(np.quantile(differences, 0.025)),
        float(np.quantile(differences, 0.975)),
    )
