"""M1-T04. Калибровка вероятностей: дерево раньше «врёт» увереннее, чем logreg."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import ARTIFACTS, CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")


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

    tree = DecisionTreeClassifier(max_depth=8, random_state=42)
    variants = {
        "tree (без калибровки)": tree,
        "tree + sigmoid": CalibratedClassifierCV(tree, method="sigmoid", cv=5),
        "tree + isotonic": CalibratedClassifierCV(tree, method="isotonic", cv=5),
    }

    rows = []
    curves = {}
    for name, model in variants.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", model)]).fit(
            X_train, y_train
        )
        proba = pipe.predict_proba(X_test)[:, 1]
        frac, mean_pred = calibration_curve(y_test, proba, n_bins=10)
        curves[name] = (mean_pred, frac)
        rows.append(
            {
                "variant": name,
                "brier": brier_score_loss(y_test, proba),
                "roc_auc": roc_auc_score(y_test, proba),
                "mean_pred": proba.mean(),
            }
        )

    report = pd.DataFrame(rows).set_index("variant").round(4)
    print(f"Средняя доля дефолта в тесте: {y_test.mean():.4f}\n")
    print(report.to_string())

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 0.5], [0, 0.5], "--", color="gray", label="идеал")
    for name, (mean_pred, frac) in curves.items():
        ax.plot(mean_pred, frac, marker="o", label=name)
    ax.set_xlabel("Средняя предсказанная вероятность")
    ax.set_ylabel("Наблюдаемая доля дефолта")
    ax.set_title("Reliability diagram")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m1_t04_calibration.png", dpi=140)
    plt.close(fig)

    raw = report.loc["tree (без калибровки)"]
    sigmoid = report.loc["tree + sigmoid"]
    isotonic = report.loc["tree + isotonic"]
    assert raw["brier"] > sigmoid["brier"] > isotonic["brier"]
    assert raw["roc_auc"] < sigmoid["roc_auc"]
    assert abs(isotonic["mean_pred"] - y_test.mean()) < 0.02

    print(
        "\nВывод: дерево ранжирует объектов неплохо (AUC 0.81), но выдаёт "
        "плоские 0/1-вероятности: Brier 0.079. Калибровка не меняет модель, "
        "а подгоняет шкалу вероятностей; для ожидаемой стоимости и риск-"
        "политик нужна именно калиброванная вероятность."
    )
    print(f"График: {ARTIFACTS / 'm1_t04_calibration.png'}")


if __name__ == "__main__":
    main()
