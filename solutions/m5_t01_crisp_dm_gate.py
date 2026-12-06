"""M5-T01. CRISP-DM и offline acceptance gate перед деплоем."""

from __future__ import annotations

import warnings

import pandas as pd

from lifecycle_common import (
    LIFECYCLE_ALL,
    fit_logistic,
    load_lifecycle,
    metrics_at,
    score_logistic,
)

warnings.filterwarnings("ignore")

FN_COST = 5000
FP_COST = 200


def main() -> None:
    data = load_lifecycle()
    train = data["split"] == "train"
    validation = data["split"] == "validation"

    model = fit_logistic(data, train, LIFECYCLE_ALL)
    train_proba = score_logistic(model, data, train, LIFECYCLE_ALL)
    val_proba = score_logistic(model, data, validation, LIFECYCLE_ALL)

    train_metrics = metrics_at(data.loc[train, "churn"], train_proba, 0.5, FN_COST, FP_COST)
    val_metrics = metrics_at(
        data.loc[validation, "churn"], val_proba, 0.3, FN_COST, FP_COST
    )
    positives = int(data.loc[validation, "churn"].sum())
    dummy_cost = positives * FN_COST

    print("Данные:")
    print(f"  train: {train.sum()} строк, churn={data.loc[train, 'churn'].mean():.3f}")
    print(
        f"  validation: {validation.sum()} строк, "
        f"churn={data.loc[validation, 'churn'].mean():.3f}"
    )
    print(f"  online: {(data['split'].isin(['shadow', 'canary', 'ab', 'monitor'])).sum()} строк")
    print()
    print(
        f"Train: ROC-AUC={train_metrics['auc']:.3f}, recall={train_metrics['recall']:.3f}"
    )
    print(
        f"Validation @0.30: ROC-AUC={val_metrics['auc']:.3f}, "
        f"recall={val_metrics['recall']:.3f}, precision={val_metrics['precision']:.3f}, "
        f"cost={val_metrics['cost']:,.0f}"
    )
    print(f"  dummy «все останутся»: cost={dummy_cost:,.0f}")
    print()

    artifacts = pd.DataFrame(
        [
            ("Business understanding", "business_case.md: цель, FN/FP, метрика"),
            ("Data understanding", "DATA_DICTIONARY.md + профиль split/churn"),
            ("Data preparation", "Pipeline: imputer + scaler + OneHot"),
            ("Modeling", "baseline logistic + threshold на validation"),
            ("Evaluation", "acceptance gate: AUC, recall, cost"),
            ("Deployment", "shadow → canary → A/B (следующие шаги)"),
            ("Monitoring", "data quality / drift / delayed labels"),
        ],
        columns=["Этап CRISP-DM", "Артефакт"],
    )
    print(artifacts.to_string(index=False))

    gate_pass = (
        val_metrics["auc"] >= 0.78
        and val_metrics["recall"] >= 0.50
        and val_metrics["cost"] < 0.60 * dummy_cost
    )
    print(f"\nAcceptance gate: {'PASS' if gate_pass else 'FAIL'}")
    print(
        "Правило: в прод не идём, пока на validation не выполнены AUC ≥ 0.78, "
        "recall ≥ 0.50 при пороге 0.30 и стоимость < 60% от «все останутся»."
    )

    assert val_metrics["auc"] >= 0.78
    assert val_metrics["recall"] >= 0.50
    assert val_metrics["cost"] < 0.60 * dummy_cost
    assert gate_pass


if __name__ == "__main__":
    main()
