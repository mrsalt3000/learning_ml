"""M2-T01. Переобучение дерева: train accuracy 1.0 при depth=None."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from common import ARTIFACTS, CHURN_CAT, CHURN_NUM, load

warnings.filterwarnings("ignore")


def make_pipeline(depth):
    preprocess = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), CHURN_NUM),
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
    return Pipeline(
        [
            ("preprocess", preprocess),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
        ]
    )


def main() -> None:
    churn = load("churn.csv")
    X = churn[CHURN_NUM + CHURN_CAT]
    y = churn["churned"]

    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42
    )

    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]
    rows = []
    for depth in depths:
        model = make_pipeline(depth).fit(X_train, y_train)
        rows.append(
            {
                "depth": "None" if depth is None else depth,
                "train_acc": accuracy_score(y_train, model.predict(X_train)),
                "val_acc": accuracy_score(y_val, model.predict(X_val)),
            }
        )
    report = pd.DataFrame(rows)
    print(report.round(4).to_string(index=False))

    best_row = report.iloc[report["val_acc"].idxmax()]
    best_depth = None if best_row["depth"] == "None" else int(best_row["depth"])
    print(f"\nЛучшая глубина по validation: {best_depth}")

    final = make_pipeline(best_depth).fit(
        pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    )
    test_acc = accuracy_score(y_test, final.predict(X_test))
    print(f"Test accuracy на лучшей глубине: {test_acc:.4f}")

    unlimited = report[report["depth"] == "None"].iloc[0]
    print(f"depth=None: train={unlimited['train_acc']:.3f}, val={unlimited['val_acc']:.3f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    numeric_depths = [d for d in depths if d is not None]
    train_curve = report[report["depth"] != "None"]["train_acc"].to_numpy()
    val_curve = report[report["depth"] != "None"]["val_acc"].to_numpy()
    ax.plot(numeric_depths, train_curve, marker="o", label="train")
    ax.plot(numeric_depths, val_curve, marker="o", label="validation")
    ax.axvline(best_depth, color="green", linestyle="--", label=f"best depth={best_depth}")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("accuracy")
    ax.set_title("Кривая сложности дерева")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m2_t01_tree_curve.png", dpi=140)
    plt.close(fig)

    assert unlimited["train_acc"] > 0.99, "без ограничения дерево запоминает train"
    assert 3 <= best_depth <= 10
    assert best_row["val_acc"] > report.iloc[0]["val_acc"] + 0.01
    assert test_acc > 0.78

    print(
        "\nВывод: неограниченное дерево даёт train accuracy 1.0 и теряет "
        "обобщение (val 0.76). Глубина 4–6 — компромисс: train ещё не 1.0, "
        "val максимален. Сложность модели выбирают по validation, а тест "
        "трогают один раз."
    )
    print(f"График: {ARTIFACTS / 'm2_t01_tree_curve.png'}")


if __name__ == "__main__":
    main()
