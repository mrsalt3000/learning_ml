"""M3-T04. SHAP: глобальные важности, локальное объяснение и подводные камни."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import lightgbm as lgb
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common import ARTIFACTS, CHURN_CAT, CHURN_NUM, load

warnings.filterwarnings("ignore")


def main() -> None:
    churn = load("churn.csv")
    X = churn[CHURN_NUM + CHURN_CAT].copy()
    y = churn["churned"]
    for col in CHURN_CAT:
        X[col] = X[col].fillna("missing").astype("category")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    model = lgb.LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
        n_jobs=2,
    ).fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    print(f"ROC-AUC модели: {roc_auc_score(y_test, proba):.4f}")

    sample = X_test.sample(800, random_state=42)
    explainer = shap.TreeExplainer(model)
    explanation = explainer(sample)
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        values = values[:, :, 1]
    base_values = np.asarray(explanation.base_values).reshape(-1)

    mean_abs = pd.Series(
        np.abs(values).mean(axis=0), index=sample.columns
    ).sort_values(ascending=False)
    print("\nSHAP mean|value|, top-8:")
    print(mean_abs.head(8).round(4).to_string())

    risk_idx = int(np.argmax(model.predict_proba(sample)[:, 1]))
    raw_score = float(model.predict(sample.iloc[[risk_idx]], raw_score=True)[0])
    local_sum = float(values[risk_idx].sum() + base_values[risk_idx])
    print(
        f"\nЛокальная проверка аддитивности: raw={raw_score:.4f}, "
        f"base+SHAP={local_sum:.4f}, base={base_values[risk_idx]:.4f}"
    )

    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        scoring="roc_auc",
        random_state=42,
        n_jobs=2,
    )
    permutation = pd.Series(
        perm.importances_mean, index=X_test.columns
    ).sort_values(ascending=False)
    print("\nPermutation importance, top-8:")
    print(permutation.head(8).round(4).to_string())
    print(
        f"\nagent_id: SHAP={mean_abs['agent_id']:.4f}, "
        f"permutation={permutation['agent_id']:.4f}"
    )
    print(
        f"city: SHAP={mean_abs['city']:.4f}, "
        f"permutation={permutation['city']:.4f}"
    )

    shap.plots.beeswarm(explanation, max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "m3_t04_shap_beeswarm.png", dpi=140, bbox_inches="tight")
    plt.close()

    shap.plots.waterfall(explanation[risk_idx], max_display=10, show=False)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "m3_t04_shap_waterfall.png", dpi=140, bbox_inches="tight")
    plt.close()

    assert abs(raw_score - local_sum) < 1e-3, "SHAP должен складываться в raw score"
    assert set(mean_abs.head(3).index) & {
        "tenure_months",
        "support_tickets_90d",
        "contract_type",
    }
    assert mean_abs["agent_id"] > 0.30 and permutation["agent_id"] < 0.01
    assert mean_abs["city"] > 0.15 and permutation["city"] < 0.01

    print(
        "\nВывод: SHAP аддитивен: base + сумма вкладов = log-odds модели. "
        "Глобально топ — tenure, support_tickets, contract_type, но agent_id "
        "и city получают высокий SHAP из-за высокой кардинальности и "
        "корреляций, хотя permutation-вклад почти нулевой. SHAP объясняет "
        "модель, а не причинность: для решений «что изменить» нужны "
        "интервенционные эксперименты."
    )
    print(f"Графики: {ARTIFACTS / 'm3_t04_shap_beeswarm.png'}, "
          f"{ARTIFACTS / 'm3_t04_shap_waterfall.png'}")


if __name__ == "__main__":
    main()
