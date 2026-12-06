"""M5-T05. Data drift vs concept drift по неделям."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

    rows = []
    for week in range(9, 17):
        mask = data["week"] == week
        proba = score_logistic(champion, data, mask, LIFECYCLE_ALL)
        mean_pred = float(proba.mean())
        has_labels = bool(data.loc[mask, "label_available"].iloc[0])
        row = {
            "week": week,
            "psi_support": psi(
                data.loc[train, "support_tickets_90d"],
                data.loc[mask, "support_tickets_90d"],
            ),
            "psi_fee": psi(
                data.loc[train, "monthly_fee"],
                data.loc[mask, "monthly_fee"],
            ),
            "mean_pred": mean_pred,
        }
        if has_labels:
            y = data.loc[mask, "churn"]
            metrics = metrics_at(y, proba, 0.3)
            row.update(
                {
                    "auc": metrics["auc"],
                    "actual": float(y.mean()),
                    "calibration_gap": mean_pred - float(y.mean()),
                }
            )
        else:
            row.update({"auc": np.nan, "actual": np.nan, "calibration_gap": np.nan})
        rows.append(row)

    report = pd.DataFrame(rows).set_index("week")
    print("Неделя  PSI_support  PSI_fee  AUC    mean_pred  actual  gap")
    for week, row in report.iterrows():
        auc = "n/a" if pd.isna(row["auc"]) else f"{row['auc']:.3f}"
        actual = "n/a" if pd.isna(row["actual"]) else f"{row['actual']:.3f}"
        gap = "n/a" if pd.isna(row["calibration_gap"]) else f"{row['calibration_gap']:+.3f}"
        print(
            f"{week:>5}  {row['psi_support']:>10.3f}  {row['psi_fee']:>7.3f}  "
            f"{auc:>5}  {row['mean_pred']:>9.3f}  {actual:>6}  {gap:>6}"
        )

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    axes[0].plot(report.index, report["psi_support"], marker="o", label="PSI support")
    axes[0].plot(report.index, report["psi_fee"], marker="o", label="PSI fee")
    axes[0].axhline(0.2, color="red", linestyle="--", label="порог 0.2")
    axes[0].set_ylabel("PSI")
    axes[0].legend()
    axes[0].set_title("Data drift vs concept drift")

    axes[1].plot(report.index, report["auc"], marker="o", label="AUC (где есть метки)")
    axes[1].plot(report.index, report["calibration_gap"], marker="o", label="mean_pred − actual")
    axes[1].axvline(11, color="orange", linestyle="--", label="data drift")
    axes[1].axvline(14, color="red", linestyle="--", label="concept drift")
    axes[1].set_xlabel("неделя")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m5_t05_drift.png", dpi=140)
    plt.close(fig)

    week11 = report.loc[11]
    week14 = report.loc[14]

    assert week11["psi_support"] > 0.20
    assert week11["auc"] > 0.75
    assert abs(week11["calibration_gap"]) < 0.05
    assert week14["auc"] < 0.72
    assert week14["psi_support"] < 0.05
    assert week14["calibration_gap"] > 0.10

    print(
        "\nВывод: недели 11–13 — data drift: PSI признаков высокий, AUC держится, "
        "средняя вероятность совпадает с фактом. Неделя 14 — concept drift: "
        "распределения вернулись к baseline (PSI низкий), но AUC падает до 0.68, "
        "а модель переоценивает churn на 0.13. Первое лечится обновлением "
        "диапазонов/калибровки, второе — переобучением на новых метках."
    )
    print(f"График: {ARTIFACTS / 'm5_t05_drift.png'}")


if __name__ == "__main__":
    main()
