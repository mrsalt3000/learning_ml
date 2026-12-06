"""M1-T02. Нормализация: почему KNN без масштабирования «не видит» сигнал."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from common import CREDIT_CORE, load

warnings.filterwarnings("ignore")


def main() -> None:
    credit = load("credit_default.csv")
    rng = np.random.default_rng(0)
    sample = rng.choice(len(credit), 6000, replace=False)
    credit = credit.iloc[sample].reset_index(drop=True)

    X = credit[CREDIT_CORE]
    y = credit["defaulted"]

    print("Разброс признаков (std, range):")
    spread = X.agg(["min", "max", "std"]).T
    spread["range"] = spread["max"] - spread["min"]
    print(spread.sort_values("std", ascending=False).round(2).head(8).to_string())
    print()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    variants = {
        "без масштаба": None,
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
    }

    rows = []
    for name, scaler in variants.items():
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scaler is not None:
            steps.append(("scaler", scaler))
        steps.append(
            ("model", KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1))
        )
        pipe = Pipeline(steps).fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "variant": name,
                "roc_auc": roc_auc_score(y_test, proba),
                "f1": f1_score(y_test, proba >= 0.5),
            }
        )

    report = pd.DataFrame(rows).set_index("variant").round(3)
    print(report.to_string())

    raw = report.loc["без масштаба", "roc_auc"]
    standard = report.loc["StandardScaler", "roc_auc"]
    minmax = report.loc["MinMaxScaler", "roc_auc"]

    assert raw < 0.60, "без масштаба доход «съедает» расстояние"
    assert standard > 0.75 and minmax > 0.75
    assert standard - raw > 0.20

    print(
        "\nВывод: KNN сравнивает евклидово расстояние. income в рублях "
        "доминирует над debt_to_income (0..1) и age (18..75), поэтому без "
        "масштабирования модель фактически ищет соседей по доходу."
    )


if __name__ == "__main__":
    main()
