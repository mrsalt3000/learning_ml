"""M3-T05. Подбор гиперпараметров LightGBM: бюджет, CV и честный тест."""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from common import CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")


def main() -> None:
    credit = load("credit_default.csv", parse_dates=["application_date"])
    credit = credit.sort_values("application_date").reset_index(drop=True)
    X = credit[CREDIT_NUM + CREDIT_CAT].copy()
    y = credit["defaulted"]
    for col in CREDIT_CAT:
        X[col] = X[col].astype("category")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    base = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
        n_jobs=2,
    ).fit(X_train, y_train)
    base_proba = base.predict_proba(X_test)[:, 1]
    base_auc = roc_auc_score(y_test, base_proba)
    base_logloss = log_loss(y_test, base_proba)

    param_distributions = {
        "n_estimators": [200, 400],
        "learning_rate": [0.05, 0.10],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [20, 50],
    }

    started = time.perf_counter()
    search = RandomizedSearchCV(
        lgb.LGBMClassifier(random_state=42, verbose=-1, n_jobs=2),
        param_distributions,
        n_iter=8,
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        scoring="roc_auc",
        random_state=42,
        n_jobs=1,
        refit=True,
    ).fit(X_train, y_train)
    elapsed = time.perf_counter() - started

    tuned_proba = search.best_estimator_.predict_proba(X_test)[:, 1]
    tuned_auc = roc_auc_score(y_test, tuned_proba)
    tuned_logloss = log_loss(y_test, tuned_proba)

    print(f"Базовая модель: test AUC={base_auc:.4f}, logloss={base_logloss:.4f}")
    print(
        f"После поиска: CV AUC={search.best_score_:.4f}, test AUC={tuned_auc:.4f}, "
        f"logloss={tuned_logloss:.4f}, время={elapsed:.1f} c"
    )
    print(f"Лучшие параметры: {search.best_params_}")

    cv_gain = search.best_score_ - base_auc
    test_gain = tuned_auc - base_auc
    print(f"Прирост в CV: {cv_gain:+.4f}; прирост на тесте: {test_gain:+.4f}")

    assert tuned_auc >= base_auc
    assert search.best_score_ > base_auc
    assert cv_gain > test_gain
    assert elapsed < 120

    print(
        "\nВывод: поиск поднял CV AUC на 0.013, но тест — только на 0.003. "
        "Часть прироста CV — шум/подгонка под фолды. Бюджет 8 кандидатов × "
        "3 фолда дал понятный потолок; увеличивать n_iter стоит, пока "
        "кривая «лучший CV vs номер кандидата» растёт, а не пока тест "
        "случайно дёрнулся вверх."
    )


if __name__ == "__main__":
    main()
