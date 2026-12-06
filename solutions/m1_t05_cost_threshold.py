"""M1-T05. Порог под бизнес-стоимость: FN дороже FP в 25 раз."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import ARTIFACTS, CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")

FN_COST = 5000
FP_COST = 200


def main() -> None:
    credit = load("credit_default.csv")
    X = credit[CREDIT_NUM + CREDIT_CAT]
    y = credit["defaulted"]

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
    model = Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=3000)),
        ]
    ).fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()

    thresholds = np.linspace(0.01, 0.90, 90)
    costs = []
    for threshold in thresholds:
        tn, fp, fn, tp = confusion_matrix(y_true, proba >= threshold).ravel()
        costs.append(fn * FN_COST + fp * FP_COST)
    costs = np.array(costs)
    best_idx = int(np.argmin(costs))
    best_threshold = float(thresholds[best_idx])
    best_cost = float(costs[best_idx])

    tn, fp, fn, tp = confusion_matrix(y_true, proba >= 0.5).ravel()
    cost_05 = fn * FN_COST + fp * FP_COST

    order = np.argsort(-proba)
    top_k = 500
    pred_top = np.zeros_like(proba, dtype=bool)
    pred_top[order[:top_k]] = True
    tn_k, fp_k, fn_k, tp_k = confusion_matrix(y_true, pred_top).ravel()
    cost_top = fn_k * FN_COST + fp_k * FP_COST

    print(f"ROC-AUC: {roc_auc_score(y_true, proba):.4f}")
    print(f"Стоимость при пороге 0.50: {cost_05:,.0f} (FN={fn}, FP={fp})")
    print(
        f"Оптимальный порог: {best_threshold:.3f}; стоимость {best_cost:,.0f}; "
        f"экономия {1 - best_cost / cost_05:.1%}"
    )
    print(
        f"Ограничение «проверить 500 клиентов»: стоимость {cost_top:,.0f} "
        f"(TP={tp_k}, FP={fp_k}, FN={fn_k})"
    )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thresholds, costs / 1e6)
    ax.axvline(best_threshold, color="green", linestyle="--", label="оптимум")
    ax.axvline(0.5, color="red", linestyle="--", label="0.5")
    ax.set_xlabel("Порог")
    ax.set_ylabel("Ожидаемая стоимость, млн")
    ax.set_title("Стоимость ошибок vs порог")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m1_t05_cost_curve.png", dpi=140)
    plt.close(fig)

    assert roc_auc_score(y_true, proba) > 0.85
    assert best_threshold < 0.10
    assert best_cost < 0.60 * cost_05
    assert cost_top > best_cost

    print(
        "\nВывод: при FN=5000 и FP=200 оптимальный порог уходит далеко влево "
        "(≈0.05). Модель с порогом 0.5 «экономит» на ложных тревогах, но "
        "теряет сотни реальных дефолтов; стоимость считается по матрице ошибок."
    )
    print(f"График: {ARTIFACTS / 'm1_t05_cost_curve.png'}")


if __name__ == "__main__":
    main()
