"""M3-T03. CatBoost vs LightGBM на high-cardinality категориях."""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from common import CHURN_CAT, CHURN_NUM, load

warnings.filterwarnings("ignore")


def main() -> None:
    churn = load("churn.csv")
    X = churn[CHURN_NUM + CHURN_CAT].copy()
    y = churn["churned"]
    for col in CHURN_CAT:
        X[col] = X[col].fillna("missing").astype(str)

    train_idx, test_idx = train_test_split(
        np.arange(len(churn)), test_size=0.30, stratify=y, random_state=42
    )

    X_lgb = X.copy()
    for col in CHURN_CAT:
        X_lgb[col] = X_lgb[col].astype("category")

    started = time.perf_counter()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
        n_jobs=2,
    ).fit(X_lgb.iloc[train_idx], y.iloc[train_idx])
    lgb_time = time.perf_counter() - started

    started = time.perf_counter()
    cat_model = CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        random_seed=42,
        verbose=0,
        thread_count=2,
        cat_features=CHURN_CAT,
    ).fit(X.iloc[train_idx], y.iloc[train_idx])
    cat_time = time.perf_counter() - started

    rows = []
    for name, model, data, elapsed in [
        ("LightGBM", lgb_model, X_lgb, lgb_time),
        ("CatBoost", cat_model, X, cat_time),
    ]:
        proba = model.predict_proba(data.iloc[test_idx])[:, 1]
        rows.append(
            {
                "model": name,
                "roc_auc": roc_auc_score(y.iloc[test_idx], proba),
                "logloss": log_loss(y.iloc[test_idx], proba),
                "seconds": elapsed,
            }
        )

    report = pd.DataFrame(rows).set_index("model").round(4)
    print(report.to_string())

    assert report.loc["CatBoost", "roc_auc"] > report.loc["LightGBM", "roc_auc"]
    assert report.loc["CatBoost", "logloss"] < report.loc["LightGBM", "logloss"]
    assert report.loc["CatBoost", "seconds"] > report.loc["LightGBM", "seconds"]

    print(
        "\nВывод: на 200 агентах и 50 городах CatBoost выше по AUC и заметно "
        "лучше по logloss: ordered target statistics не дают категории "
        "«подсмотреть» собственный target. LightGBM быстрее в 10+ раз, но "
        "на таких кардинальностях требует аккуратной настройки "
        "cat_smooth / min_data_per_group. Выбор — по бюджету и качеству, "
        "а не по «CatBoost всегда лучше»."
    )


if __name__ == "__main__":
    main()
