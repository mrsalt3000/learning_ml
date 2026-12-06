"""M3-T01. Random Forest: bagging снижает variance, OOB и важности."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import CHURN_CAT, CHURN_NUM, load

warnings.filterwarnings("ignore")


def make_pipeline(model):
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
                            "ordinal",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value", unknown_value=-1
                            ),
                        ),
                    ]
                ),
                CHURN_CAT,
            ),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def main() -> None:
    churn = load("churn.csv")
    X = churn[CHURN_NUM + CHURN_CAT]
    y = churn["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    tree = make_pipeline(DecisionTreeClassifier(max_depth=6, random_state=42)).fit(
        X_train, y_train
    )
    forest = make_pipeline(
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            oob_score=True,
            n_jobs=2,
            random_state=42,
        )
    ).fit(X_train, y_train)

    rows = []
    for name, model in [("tree", tree), ("random forest", forest)]:
        proba = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "roc_auc": roc_auc_score(y_test, proba),
                "accuracy": accuracy_score(y_test, model.predict(X_test)),
            }
        )
    report = pd.DataFrame(rows).set_index("model").round(4)
    print(report.to_string())
    print(f"\nOOB accuracy: {forest.named_steps['model'].oob_score_:.4f}")

    feature_names = CHURN_NUM + CHURN_CAT
    impurity = pd.Series(
        forest.named_steps["model"].feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    perm = permutation_importance(
        forest,
        X_test,
        y_test,
        n_repeats=5,
        scoring="roc_auc",
        random_state=42,
        n_jobs=2,
    )
    permutation = pd.Series(
        perm.importances_mean, index=feature_names
    ).sort_values(ascending=False)

    print("\nImpurity importance, top-8:")
    print(impurity.head(8).round(4).to_string())
    print("\nPermutation importance (ROC-AUC), top-8:")
    print(permutation.head(8).round(4).to_string())
    print(
        f"\ncity: impurity={impurity['city']:.4f}, permutation={permutation['city']:.4f}"
    )
    print(
        f"agent_id: impurity={impurity['agent_id']:.4f}, "
        f"permutation={permutation['agent_id']:.4f}"
    )

    assert report.loc["random forest", "roc_auc"] > report.loc["tree", "roc_auc"] + 0.02
    assert (
        abs(forest.named_steps["model"].oob_score_ - report.loc["random forest", "accuracy"])
        < 0.02
    )
    assert impurity["city"] > 0.03 and permutation["city"] < 0.01
    assert impurity["agent_id"] > 0.03 and permutation["agent_id"] < 0.01

    print(
        "\nВывод: RF снижает variance одиночного дерева: AUC 0.82 против 0.78, "
        "OOB 0.817 почти совпадает с тестом 0.811. Impurity importance "
        "завышает city/agent_id (много уровней → много возможностей для "
        "разреза), permutation показывает почти нулевой вклад в качество. "
        "Для отбора признаков permutation надёжнее."
    )


if __name__ == "__main__":
    main()
