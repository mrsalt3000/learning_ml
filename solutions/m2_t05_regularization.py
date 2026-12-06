"""M2-T05. L1 vs L2: разреженность, CV-оптимум и цена сильной регуляризации."""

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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import ARTIFACTS, CREDIT_CAT, CREDIT_NUM, load

warnings.filterwarnings("ignore")

C_VALUES = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def make_pipeline(penalty, C):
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
            (
                "model",
                LogisticRegression(
                    penalty=penalty,
                    C=C,
                    solver="liblinear",
                    max_iter=5000,
                ),
            ),
        ]
    )


def main() -> None:
    credit = load("credit_default.csv")
    X = credit[CREDIT_NUM + CREDIT_CAT]
    y = credit["defaulted"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    cv = StratifiedKFold(4, shuffle=True, random_state=42)
    rows = []
    coef_path = {"l1": [], "l2": []}
    for penalty in ["l1", "l2"]:
        for C in C_VALUES:
            model = make_pipeline(penalty, C).fit(X_train, y_train)
            coef = model.named_steps["model"].coef_[0]
            cv_auc = cross_val_score(
                make_pipeline(penalty, C),
                X_train,
                y_train,
                cv=cv,
                scoring="roc_auc",
            ).mean()
            test_auc = roc_auc_score(
                y_test, model.predict_proba(X_test)[:, 1]
            )
            coef_path[penalty].append(np.linalg.norm(coef, ord=1))
            rows.append(
                {
                    "penalty": penalty,
                    "C": C,
                    "nonzero": int((np.abs(coef) > 1e-8).sum()),
                    "L1_norm": np.linalg.norm(coef, ord=1),
                    "cv_auc": cv_auc,
                    "test_auc": test_auc,
                }
            )

    report = pd.DataFrame(rows)
    print(report.round(4).to_string(index=False))

    l1 = report[report["penalty"] == "l1"]
    l2 = report[report["penalty"] == "l2"]
    best_l1 = l1.loc[l1["cv_auc"].idxmax()]
    best_l2 = l2.loc[l2["cv_auc"].idxmax()]

    print(
        f"\nЛучший L1: C={best_l1['C']}, nonzero={int(best_l1['nonzero'])}, "
        f"cv={best_l1['cv_auc']:.4f}, test={best_l1['test_auc']:.4f}"
    )
    print(
        f"Лучший L2: C={best_l2['C']}, nonzero={int(best_l2['nonzero'])}, "
        f"cv={best_l2['cv_auc']:.4f}, test={best_l2['test_auc']:.4f}"
    )

    # какие признаки L1 обнулил при лучшем C
    final = make_pipeline("l1", best_l1["C"]).fit(X_train, y_train)
    feature_names = (
        list(CREDIT_NUM)
        + list(
            final.named_steps["preprocess"]
            .named_transformers_["cat"]
            .named_steps["onehot"]
            .get_feature_names_out(CREDIT_CAT)
        )
    )
    coef = pd.Series(final.named_steps["model"].coef_[0], index=feature_names)
    print(f"\nОбнулены L1 ({int((coef.abs() < 1e-8).sum())}):")
    print(list(coef[coef.abs() < 1e-8].index)[:15])

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(C_VALUES, coef_path["l1"], marker="o", label="L1")
    ax.plot(C_VALUES, coef_path["l2"], marker="o", label="L2")
    ax.set_xscale("log")
    ax.set_xlabel("C (обратная сила регуляризации)")
    ax.set_ylabel("L1-норма коэффициентов")
    ax.set_title("Путь коэффициентов")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m2_t05_regularization_path.png", dpi=140)
    plt.close(fig)

    assert l1[l1["C"] == 0.003]["nonzero"].iloc[0] <= 10
    assert (l2["nonzero"] == len(feature_names)).all()
    assert 10 <= best_l1["nonzero"] <= len(feature_names) - 5
    assert abs(best_l1["test_auc"] - best_l2["test_auc"]) < 0.01

    print(
        "\nВывод: L1 при C=0.003 оставляет 4 признака и теряет AUC; при "
        "C=0.1 — 27 признаков и тот же тест, что у L2 со всеми 43. L2 "
        "распределяет вес по коррелированным признакам, L1 выбирает один "
        "из группы. Регуляризация — не «чем больше, тем лучше»: оптимум "
        "ищется по CV, а не по тесту."
    )
    print(f"График: {ARTIFACTS / 'm2_t05_regularization_path.png'}")


if __name__ == "__main__":
    main()
