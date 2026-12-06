"""M1-T03. ROC-AUC vs PR-AUC на сильном дисбалансе (fraud)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import FRAUD_CAT, FRAUD_NUM, load

warnings.filterwarnings("ignore")


def cost_at(proba, y_true, threshold: float, fn_cost: float = 5000, fp_cost: float = 50):
    pred = proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return fn * fn_cost + fp * fp_cost, fn, fp, tp, tn


def main() -> None:
    fraud = load("fraud.csv")
    X = fraud[FRAUD_NUM + FRAUD_CAT]
    y = fraud["fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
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
                FRAUD_NUM,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                FRAUD_CAT,
            ),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=4000)),
        ]
    ).fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    prevalence = y_test.mean()
    roc = roc_auc_score(y_test, proba)
    pr = average_precision_score(y_test, proba)

    precision, recall, thresholds = precision_recall_curve(y_test, proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx = int(np.argmax(f1))
    best_threshold = float(thresholds[min(best_idx, len(thresholds) - 1)])

    print(f"Доля мошенничества: {prevalence:.4f} ({int(y_test.sum())} из {len(y_test)})")
    print(f"ROC-AUC: {roc:.3f}")
    print(f"PR-AUC:  {pr:.3f}  (baseline = prevalence = {prevalence:.4f})")
    print(f"Лучший F1: {f1[best_idx]:.3f} при пороге {best_threshold:.3f}")
    print(
        f"  precision={precision[best_idx]:.3f}, recall={recall[best_idx]:.3f}"
    )

    print("\nПорог 0.5:")
    tn, fp, fn, tp = confusion_matrix(y_test, proba >= 0.5).ravel()
    print(
        f"  precision={precision_score(y_test, proba >= 0.5, zero_division=0):.3f}, "
        f"recall={recall_score(y_test, proba >= 0.5):.3f}, FP={fp}, FN={fn}"
    )

    print("\nСтоимость ошибок (FN=5000, FP=50):")
    for threshold in [0.5, 0.2, 0.1, 0.05, 0.03]:
        cost, fn, fp, tp, tn = cost_at(proba, y_test, threshold)
        print(f"  threshold={threshold:.2f}: cost={cost:,.0f}, FN={fn}, FP={fp}, TP={tp}")

    best_cost = min(
        cost_at(proba, y_test, t)[0] for t in np.linspace(0.01, 0.9, 90)
    )
    cost_05 = cost_at(proba, y_test, 0.5)[0]

    assert roc > 0.90
    assert pr < 0.40
    assert pr > 20 * prevalence
    assert best_threshold < 0.30
    assert best_cost < 0.60 * cost_05

    print(
        "\nВывод: ROC-AUC 0.94 звучит отлично, но при 0.7% мошенничества "
        "PR-AUC 0.28 показывает реальную цену ложных срабатываний. "
        "Порог выбирают по стоимости ошибок, а не по 0.5."
    )


if __name__ == "__main__":
    main()
