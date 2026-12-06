"""M5-T06. Мониторинг, решение о retrain/rollback и задержанные метки."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from common import ARTIFACTS
from lifecycle_common import (
    LIFECYCLE_ALL,
    fit_logistic,
    load_lifecycle,
    metrics_at,
    psi,
    score_logistic,
)

warnings.filterwarnings("ignore")


def main() -> None:
    data = load_lifecycle()
    train = data["split"] == "train"
    champion = fit_logistic(data, train, LIFECYCLE_ALL)

    alerts = []
    rows = []
    for week in range(9, 17):
        mask = data["week"] == week
        proba = score_logistic(champion, data, mask, LIFECYCLE_ALL)
        fee_ratio = (
            data.loc[mask, "monthly_fee_logged"].median()
            / data.loc[mask, "monthly_fee"].median()
        )
        psi_support = psi(
            data.loc[train, "support_tickets_90d"],
            data.loc[mask, "support_tickets_90d"],
        )
        psi_fee = psi(
            data.loc[train, "monthly_fee"],
            data.loc[mask, "monthly_fee"],
        )
        has_labels = bool(data.loc[mask, "label_available"].iloc[0])
        auc = np.nan
        gap = np.nan
        if has_labels:
            metrics = metrics_at(data.loc[mask, "churn"], proba, 0.3)
            auc = metrics["auc"]
            gap = float(proba.mean() - data.loc[mask, "churn"].mean())

        canary_error = np.nan
        if week in (11, 12):
            canary = (data["week"] == week) & (data["group"] == "challenger")
            canary_error = float(data.loc[canary, "error"].mean())

        row_alerts = []
        if fee_ratio < 0.01:
            row_alerts.append("pipeline_unit")
        if psi_support > 0.20 or psi_fee > 0.20:
            row_alerts.append("data_drift")
        if not np.isnan(canary_error) and canary_error > 0.02:
            row_alerts.append("canary_error")
        if not np.isnan(auc) and auc < 0.72:
            row_alerts.append("concept_drift")
        if not has_labels:
            row_alerts.append("labels_unavailable")
        for alert in row_alerts:
            alerts.append({"week": week, "alert": alert})

        rows.append(
            {
                "week": week,
                "fee_ratio": fee_ratio,
                "psi_support": psi_support,
                "psi_fee": psi_fee,
                "auc": auc,
                "gap": gap,
                "canary_error": canary_error,
                "alerts": ", ".join(row_alerts) if row_alerts else "—",
            }
        )

    report = pd.DataFrame(rows).set_index("week")
    print("Неделя  fee_ratio  PSI_sup  PSI_fee  AUC    gap     canary_err  alerts")
    for week, row in report.iterrows():
        auc = "n/a" if pd.isna(row["auc"]) else f"{row['auc']:.3f}"
        gap = "n/a" if pd.isna(row["gap"]) else f"{row['gap']:+.3f}"
        err = "n/a" if pd.isna(row["canary_error"]) else f"{row['canary_error']:.3f}"
        print(
            f"{week:>5}  {row['fee_ratio']:>8.3f}  {row['psi_support']:>7.3f}  "
            f"{row['psi_fee']:>7.3f}  {auc:>5}  {gap:>6}  {err:>10}  {row['alerts']}"
        )

    report.to_csv(ARTIFACTS / "m5_t06_monitoring.csv")
    alert_types = {(item["week"], item["alert"]) for item in alerts}
    print("\nАлерты:")
    for item in alerts:
        print(f"  week {item['week']:>2}: {item['alert']}")

    print(
        "\nПлан действий:\n"
        "  1. Неделя 9: починить единицы monthly_fee в online-пайплайне, "
        "пересчитать shadow — без этого любые метрики ниже неверны.\n"
        "  2. Недели 11–13: data drift, но AUC стабилен — обновить калибровку/"
        "диапазоны, не переобучать вслепую.\n"
        "  3. Неделя 12: canary-ошибка 3% — остановить расширение трафика, "
        "разобрать сервер/фичу, не путать с качеством модели.\n"
        "  4. Неделя 14: concept drift — обучить challenger на метках по 14-ю "
        "неделю, прогнать shadow → canary → A/B, champion держать для rollback.\n"
        "  5. Недели 15–16: меток ещё нет — смотреть proxy (распределение скоров, "
        "latency, error), не принимать решение по несозревшим меткам."
    )

    assert (9, "pipeline_unit") in alert_types
    assert (10, "pipeline_unit") in alert_types
    assert (11, "data_drift") in alert_types
    assert (12, "canary_error") in alert_types
    assert (14, "concept_drift") in alert_types
    assert (15, "labels_unavailable") in alert_types
    assert (16, "labels_unavailable") in alert_types
    assert (11, "concept_drift") not in alert_types


if __name__ == "__main__":
    main()
