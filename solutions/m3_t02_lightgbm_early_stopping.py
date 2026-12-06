"""M3-T02. LightGBM: early stopping как регуляризация числа деревьев."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from common import CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")


def main() -> None:
    credit = load("credit_default.csv", parse_dates=["application_date"])
    credit = credit.sort_values("application_date").reset_index(drop=True)
    X = credit[CREDIT_NUM + CREDIT_CAT].copy()
    y = credit["defaulted"]
    for col in CREDIT_CAT:
        X[col] = X[col].astype("category")

    train_idx, rest_idx = train_test_split(
        np.arange(len(credit)), test_size=0.40, stratify=y, random_state=42
    )
    valid_idx, test_idx = train_test_split(
        rest_idx, test_size=0.50, stratify=y.iloc[rest_idx], random_state=42
    )

    dtrain = lgb.Dataset(
        X.iloc[train_idx], y.iloc[train_idx], categorical_feature=CREDIT_CAT
    )
    dvalid = lgb.Dataset(
        X.iloc[valid_idx],
        y.iloc[valid_idx],
        reference=dtrain,
        categorical_feature=CREDIT_CAT,
    )

    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "seed": 42,
        "verbose": -1,
        "num_threads": 2,
    }

    base = lgb.train(params, dtrain, num_boost_round=1000)
    early = lgb.train(
        params,
        dtrain,
        num_boost_round=2000,
        valid_sets=[dvalid],
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(0),
        ],
    )

    rows = []
    for name, model in [("1000 деревьев", base), ("early stopping", early)]:
        rows.append(
            {
                "model": name,
                "best_iteration": model.best_iteration or 1000,
                "train_auc": roc_auc_score(
                    y.iloc[train_idx], model.predict(X.iloc[train_idx])
                ),
                "valid_auc": roc_auc_score(
                    y.iloc[valid_idx], model.predict(X.iloc[valid_idx])
                ),
                "test_auc": roc_auc_score(
                    y.iloc[test_idx], model.predict(X.iloc[test_idx])
                ),
                "test_logloss": log_loss(
                    y.iloc[test_idx], model.predict(X.iloc[test_idx])
                ),
            }
        )

    report = pd.DataFrame(rows).set_index("model").round(4)
    print(report.to_string())

    base_row = report.loc["1000 деревьев"]
    early_row = report.loc["early stopping"]

    assert base_row["train_auc"] > 0.99
    assert early_row["best_iteration"] < 500
    assert early_row["test_auc"] > base_row["test_auc"]
    assert early_row["test_logloss"] < base_row["test_logloss"]

    print(
        "\nВывод: 1000 деревьев без контроля дают train AUC 1.0 — бустинг "
        "запомнил обучающую выборку. Early stopping остановился на "
        f"{int(early_row['best_iteration'])} деревьях: test AUC "
        f"{early_row['test_auc']:.3f} против {base_row['test_auc']:.3f}, "
        f"logloss {early_row['test_logloss']:.3f} против "
        f"{base_row['test_logloss']:.3f}. Валидация должна быть отдельной "
        "от теста."
    )


if __name__ == "__main__":
    main()
