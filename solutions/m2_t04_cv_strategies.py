"""M2-T04. KFold vs Stratified vs Group vs TimeSeries: одинаковый score, разный смысл."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")


def make_pipeline():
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
                CREDIT_NUM,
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
    return Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=3000)),
        ]
    )


def main() -> None:
    credit = load("credit_default.csv", parse_dates=["application_date"])
    credit = credit.sort_values("application_date").reset_index(drop=True)
    X = credit[CREDIT_NUM + CREDIT_CAT]
    y = credit["defaulted"]
    groups = credit["client_id"]

    variants = [
        ("KFold", KFold(5, shuffle=True, random_state=42), {}),
        (
            "StratifiedKFold",
            StratifiedKFold(5, shuffle=True, random_state=42),
            {},
        ),
        ("GroupKFold", GroupKFold(5), {"groups": groups}),
        ("TimeSeriesSplit", TimeSeriesSplit(5), {}),
    ]

    rows = []
    for name, cv, kwargs in variants:
        scores = cross_val_score(
            make_pipeline(), X, y, cv=cv, scoring="roc_auc", **kwargs
        )
        rows.append(
            {
                "strategy": name,
                "fold_1": scores[0],
                "fold_2": scores[1],
                "fold_3": scores[2],
                "fold_4": scores[3],
                "fold_5": scores[4],
                "mean": scores.mean(),
                "std": scores.std(),
            }
        )

    report = pd.DataFrame(rows).set_index("strategy").round(4)
    print(report.to_string())

    strat_mean = report.loc["StratifiedKFold", "mean"]
    group_mean = report.loc["GroupKFold", "mean"]
    time_mean = report.loc["TimeSeriesSplit", "mean"]

    assert abs(group_mean - strat_mean) < 0.02
    assert time_mean < strat_mean
    assert report.loc["StratifiedKFold", "std"] > 0

    print(
        "\nВывод: KFold/Stratified дают почти одинаковый средний AUC, но "
        "отвечают на вопрос «как модель работает на случайных строках». "
        "GroupKFold — на новых клиентах, TimeSeriesSplit — на будущих "
        "заявках. Для кредитного скоринга правильнее group+time, даже если "
        "средний score ниже: это честнее."
    )


if __name__ == "__main__":
    main()
