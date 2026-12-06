"""M3-T06. Target encoding: naive, OOF и group-aware; где прячется утечка."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")

ALPHA = 20.0


def smooth_map(frame: pd.DataFrame, target: pd.Series, column: str):
    prior = float(target.mean())
    tmp = pd.DataFrame({column: frame[column].to_numpy(), "y": target.to_numpy()})
    grouped = tmp.groupby(column)["y"].agg(["mean", "count"])
    smoothed = (grouped["mean"] * grouped["count"] + prior * ALPHA) / (
        grouped["count"] + ALPHA
    )
    return smoothed, prior


def fit_and_score(train_idx, valid_idx, credit, y, mode="fold"):
    train = credit.iloc[train_idx]
    valid = credit.iloc[valid_idx]
    y_train = y.iloc[train_idx]

    encoding, prior = smooth_map(
        credit if mode == "full" else train, y if mode == "full" else y_train, "client_id"
    )

    train_features = train[CREDIT_NUM + CREDIT_CAT].copy()
    valid_features = valid[CREDIT_NUM + CREDIT_CAT].copy()
    train_features["client_te"] = train["client_id"].map(encoding).fillna(prior).to_numpy()
    valid_features["client_te"] = valid["client_id"].map(encoding).fillna(prior).to_numpy()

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
            ("te", "passthrough", ["client_te"]),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=3000)),
        ]
    ).fit(train_features, y_train)
    return roc_auc_score(y.iloc[valid_idx], model.predict_proba(valid_features)[:, 1])


def main() -> None:
    credit = load("credit_default.csv", parse_dates=["application_date"])
    y = credit["defaulted"]
    groups = credit["client_id"]

    # 1. Naive: encoding посчитан по всему train, включая validation-строки.
    full_encoding, full_prior = smooth_map(credit, y, "client_id")
    X_full = credit[CREDIT_NUM + CREDIT_CAT].copy()
    X_full["client_te"] = credit["client_id"].map(full_encoding).fillna(full_prior).to_numpy()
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
            ("te", "passthrough", ["client_te"]),
        ]
    )
    naive_scores = []
    for train_idx, valid_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(
        X_full, y
    ):
        model = Pipeline(
            [
                ("preprocess", preprocess),
                ("model", LogisticRegression(max_iter=3000)),
            ]
        ).fit(X_full.iloc[train_idx], y.iloc[train_idx])
        naive_scores.append(
            roc_auc_score(
                y.iloc[valid_idx],
                model.predict_proba(X_full.iloc[valid_idx])[:, 1],
            )
        )

    # 2. OOF по строкам: encoding считается только по train-фолду.
    row_scores = []
    for train_idx, valid_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(
        credit, y
    ):
        row_scores.append(fit_and_score(train_idx, valid_idx, credit, y, mode="fold"))

    # 3. Group OOF: validation-клиенты не встречаются в train-фолде.
    group_scores = []
    for train_idx, valid_idx in GroupKFold(5).split(credit, y, groups):
        group_scores.append(fit_and_score(train_idx, valid_idx, credit, y, mode="fold"))

    # 4. Новые клиенты: честный holdout.
    train_idx, valid_idx = next(
        GroupShuffleSplit(1, test_size=0.25, random_state=42).split(credit, y, groups)
    )
    unseen_score = fit_and_score(train_idx, valid_idx, credit, y, mode="fold")

    print(f"Naive full-train TE + StratifiedKFold: {np.mean(naive_scores):.4f}")
    print(f"OOF TE + StratifiedKFold:              {np.mean(row_scores):.4f}")
    print(f"OOF TE + GroupKFold:                   {np.mean(group_scores):.4f}")
    print(f"OOF TE + новые клиенты (holdout):       {unseen_score:.4f}")

    naive_mean = float(np.mean(naive_scores))
    row_mean = float(np.mean(row_scores))
    group_mean = float(np.mean(group_scores))

    assert naive_mean - row_mean > 0.04
    assert abs(group_mean - unseen_score) < 0.02
    assert group_mean > 0.85

    print(
        "\nВывод: naive target encoding даёт CV 0.94 — это утечка: каждая "
        "validation-строка внесла свой target в среднее. OOF снижает оценку "
        "до 0.87; GroupKFold и проверка на новых клиентах дают ~0.88. "
        "Для high-cardinality ID используйте OOF/ordered target statistics "
        "(CatBoost) и группировку по клиенту, иначе CV измеряет память, "
        "а не обобщение."
    )


if __name__ == "__main__":
    main()
