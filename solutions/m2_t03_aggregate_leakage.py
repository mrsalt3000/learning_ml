"""M2-T03. Агрегированная утечка: client_default_rate посчитан по target."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")


def run(X, y, numeric_cols):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    preprocess = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CREDIT_CAT,
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=3000)),
        ]
    ).fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    return roc_auc_score(y_test, proba), average_precision_score(y_test, proba)


def main() -> None:
    credit = load("credit_default.csv")
    y = credit["defaulted"]

    clean_auc, clean_pr = run(
        credit[CREDIT_NUM + CREDIT_CAT], y, CREDIT_NUM
    )
    leaky_cols = CREDIT_NUM + ["client_default_rate"]
    leaky_auc, leaky_pr = run(
        credit[leaky_cols + CREDIT_CAT], y, leaky_cols
    )

    print(f"client_default_rate: корреляция с target = {credit['client_default_rate'].corr(y):.3f}")
    print(f"Уникальных значений: {credit['client_default_rate'].nunique()}")
    print(f"Средняя доля дефолта: {y.mean():.4f}\n")
    print(f"Без client_default_rate: ROC-AUC={clean_auc:.4f}, PR-AUC={clean_pr:.4f}")
    print(f"С client_default_rate:   ROC-AUC={leaky_auc:.4f}, PR-AUC={leaky_pr:.4f}")

    assert clean_auc < 0.90
    assert leaky_auc > 0.95
    assert leaky_auc - clean_auc > 0.05

    print(
        "\nВывод: client_default_rate — это средний target по всем заявкам "
        "клиента, включая текущую. Для клиента с одной заявкой он равен "
        "целевому признаку. Такую колонку нельзя использовать при скоринге: "
        "в момент решения будущий дефолт ещё неизвестен. Правильная замена — "
        "историческая частота дефолтов строго до даты заявки (и только для "
        "прошлых заявок клиента)."
    )


if __name__ == "__main__":
    main()
