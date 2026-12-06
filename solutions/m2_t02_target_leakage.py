"""M2-T02. Post-outcome утечка: признаки, которых не существует на момент прогноза."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CHURN_CAT, CHURN_LEAK, CHURN_NUM, load

warnings.filterwarnings("ignore")


def build_pipeline(cat_cols):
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
                CHURN_NUM,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=5,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=200, learning_rate=0.07, random_state=42
                ),
            ),
        ]
    )


def main() -> None:
    churn = load("churn.csv")
    y = churn["churned"]

    leaky_cat = CHURN_CAT + CHURN_LEAK
    X_clean = churn[CHURN_NUM + CHURN_CAT]
    X_leaky = churn[CHURN_NUM + leaky_cat].copy()
    for col in CHURN_LEAK:
        X_leaky[col] = X_leaky[col].astype("object")

    print("Доля пропусков в «лишних» колонках по классам:")
    missing = (
        churn.groupby("churned")[CHURN_LEAK]
        .apply(lambda frame: frame.isna().mean())
        .T.round(3)
    )
    print(missing.to_string())
    print()

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y, test_size=0.25, stratify=y, random_state=42
    )
    clean = build_pipeline(CHURN_CAT).fit(X_train, y_train)
    clean_auc = roc_auc_score(y_test, clean.predict_proba(X_test)[:, 1])

    Xl_train, Xl_test, yl_train, yl_test = train_test_split(
        X_leaky, y, test_size=0.25, stratify=y, random_state=42
    )
    leaky = build_pipeline(leaky_cat).fit(Xl_train, yl_train)
    leaky_auc = roc_auc_score(yl_test, leaky.predict_proba(Xl_test)[:, 1])

    print(f"ROC-AUC без post-outcome колонок: {clean_auc:.4f}")
    print(f"ROC-AUC с cancellation_reason / exit_survey / account_closed_date: {leaky_auc:.4f}")
    print(f"Прирост: {leaky_auc - clean_auc:+.4f}")

    assert clean_auc < 0.88
    assert leaky_auc > 0.97
    assert leaky_auc - clean_auc > 0.10

    print(
        "\nВывод: cancellation_reason и exit_survey_score заполняются только "
        "после оттока, а account_closed_date — после закрытия. Модель "
        "«предсказывает» отток по факту оттока. Проверка: доступен ли признак "
        "в момент скоринга? Если нет — это утечка, а не сильный предиктор."
    )


if __name__ == "__main__":
    main()
