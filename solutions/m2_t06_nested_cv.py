"""M2-T06. Nested CV: почему выбор гиперпараметров по тесту — самообман."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
            ("model", DecisionTreeClassifier(random_state=42)),
        ]
    )


def main() -> None:
    credit = load("credit_default.csv")
    rng = np.random.default_rng(7)
    sample = rng.choice(len(credit), 5000, replace=False)
    data = credit.iloc[sample].reset_index(drop=True)
    X = data[CREDIT_NUM + CREDIT_CAT]
    y = data["defaulted"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    grid = {
        "model__max_depth": [2, 3, 4, 5, 6, 8, 10, 12, None],
        "model__min_samples_leaf": [1, 5, 10, 20, 50],
    }
    inner_cv = StratifiedKFold(5, shuffle=True, random_state=42)

    search = GridSearchCV(
        make_pipeline(), grid, cv=inner_cv, scoring="roc_auc", n_jobs=-1
    ).fit(X_train, y_train)

    test_auc = roc_auc_score(
        y_test, search.best_estimator_.predict_proba(X_test)[:, 1]
    )

    # Ошибка: выбрать гиперпараметры по тесту.
    wrong_best = -1.0
    wrong_params = None
    for params in search.cv_results_["params"]:
        model_params = {
            key.split("__", 1)[1]: value for key, value in params.items()
        }
        candidate = make_pipeline()
        candidate.set_params(model__max_depth=model_params["max_depth"])
        candidate.set_params(
            model__min_samples_leaf=model_params["min_samples_leaf"]
        )
        candidate.fit(X_train, y_train)
        score = roc_auc_score(
            y_test, candidate.predict_proba(X_test)[:, 1]
        )
        if score > wrong_best:
            wrong_best = score
            wrong_params = params

    nested = cross_val_score(
        GridSearchCV(
            make_pipeline(), grid, cv=inner_cv, scoring="roc_auc", n_jobs=-1
        ),
        X,
        y,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        scoring="roc_auc",
        n_jobs=-1,
    )

    print("Схема оценки                              ROC-AUC")
    print(f"  best CV внутри train                     {search.best_score_:.4f}")
    print(f"  этот же лучший pipeline на test          {test_auc:.4f}")
    print(f"  max по test (неправильный выбор)         {wrong_best:.4f}")
    print(f"  nested CV (5 outer × 5 inner)            {nested.mean():.4f} ± {nested.std():.4f}")
    print(f"\nЛучшие параметры по CV: {search.best_params_}")
    print(f"Параметры, выбранные по тесту: {wrong_params}")

    assert wrong_best - test_auc > 0.02, "выбор по тесту должен завышать оценку"
    assert abs(nested.mean() - search.best_score_) < 0.02
    assert search.best_score_ - test_auc < 0.01

    print(
        f"\nВывод: max по тесту {wrong_best:.3f} — это не качество модели, а "
        f"подгонка под конкретные {len(y_test)} строк. Nested CV "
        f"{nested.mean():.3f} оценивает всю процедуру «выбрать гиперпараметры "
        f"по CV и обучить»; он близок к CV {search.best_score_:.3f}, а не к "
        "подобранному по тесту максимуму. Тест нужен для одного финального "
        "числа, а не для перебора."
    )


if __name__ == "__main__":
    main()
