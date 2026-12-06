"""M1-T06. Мультиклассовые метрики: macro, weighted и «провал» среднего класса."""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import STUDENT_FEATURES, load

warnings.filterwarnings("ignore")


def evaluate(X_train, X_test, y_train, y_test, class_weight=None):
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(max_iter=5000, class_weight=class_weight),
            ),
        ]
    ).fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "accuracy": (pred == y_test).mean(),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "weighted_f1": f1_score(y_test, pred, average="weighted"),
        "per_class": f1_score(
            y_test, pred, average=None, labels=["STEM", "Humanities", "Mixed"]
        ),
        "pred": pred,
    }


def main() -> None:
    students = load("students_scores.csv")
    X = students[STUDENT_FEATURES]
    y = students["track"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    base = evaluate(X_train, X_test, y_train, y_test)
    balanced = evaluate(X_train, X_test, y_train, y_test, class_weight="balanced")

    labels = ["STEM", "Humanities", "Mixed"]
    report = pd.DataFrame(
        {
            "base F1": base["per_class"],
            "balanced F1": balanced["per_class"],
        },
        index=labels,
    ).round(3)
    print("F1 по классам:")
    print(report.to_string())
    print()
    print(
        f"base:     accuracy={base['accuracy']:.3f}, macro-F1={base['macro_f1']:.3f}, "
        f"weighted-F1={base['weighted_f1']:.3f}"
    )
    print(
        f"balanced: accuracy={balanced['accuracy']:.3f}, macro-F1={balanced['macro_f1']:.3f}, "
        f"weighted-F1={balanced['weighted_f1']:.3f}"
    )

    print("\nConfusion matrix (base), строки — истина, столбцы — прогноз:")
    print(pd.DataFrame(confusion_matrix(y_test, base["pred"], labels=labels), index=labels, columns=labels))
    print("\nclassification_report (balanced):")
    print(classification_report(y_test, balanced["pred"], zero_division=0))

    assert base["per_class"][2] < 0.60, "Mixed — самый слабый класс"
    assert balanced["macro_f1"] > base["macro_f1"]
    assert balanced["per_class"][2] > 0.60

    print(
        "\nВывод: accuracy 0.747 и weighted-F1 0.735 маскируют Mixed-F1 0.52. "
        "Macro-F1 считает все классы равными и сразу показывает провал; "
        "class_weight='balanced' поднимает Mixed, но не делает его идеальным — "
        "класс действительно пересекается с соседями."
    )


if __name__ == "__main__":
    main()
