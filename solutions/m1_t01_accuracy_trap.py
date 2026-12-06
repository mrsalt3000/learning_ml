"""M1-T01. Accuracy на несбалансированных данных: почему 78% ничего не значат."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CHURN_CAT, CHURN_NUM, load

warnings.filterwarnings("ignore")


def main() -> None:
    churn = load("churn.csv")
    X = churn[CHURN_NUM + CHURN_CAT]
    y = churn["churned"]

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
                CHURN_NUM,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CHURN_CAT,
            ),
        ]
    )

    models = {
        "dummy (все — 0)": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=3000),
    }

    rows = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", model)]).fit(X_train, y_train)
        fitted[name] = pipe
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred),
                "f1": f1_score(y_test, pred),
                "roc_auc": roc_auc_score(y_test, proba),
                "pr_auc": average_precision_score(y_test, proba),
            }
        )

    report = pd.DataFrame(rows).set_index("model").round(3)
    print(f"Доля оттока: {y.mean():.3f}\n")
    print(report.to_string())
    print("\nConfusion matrix logreg [ [TN, FP], [FN, TP] ]:")
    print(confusion_matrix(y_test, fitted["logreg"].predict(X_test)))

    dummy = report.loc["dummy (все — 0)"]
    logreg = report.loc["logreg"]
    assert dummy["accuracy"] > 0.75, "dummy должен давать высокую accuracy"
    assert dummy["recall"] == 0.0, "dummy не находит ни одного отточника"
    assert logreg["recall"] > 0.35, "logreg должен ловить заметную часть оттока"
    assert logreg["roc_auc"] > 0.80
    assert logreg["accuracy"] < dummy["accuracy"] + 0.05, "accuracy почти не растёт"

    print(
        "\nВывод: accuracy 0.78 у dummy — это «все живы». Для кампании удержания "
        "нужны recall/PR-AUC: сколько реальных отточников мы находим."
    )


if __name__ == "__main__":
    main()
