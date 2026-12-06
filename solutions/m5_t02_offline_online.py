"""M5-T02. Offline/online несогласованность: monthly_fee в тысячах."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from lifecycle_common import (
    LIFECYCLE_ALL,
    LIFECYCLE_CAT,
    fit_lightgbm,
    load_lifecycle,
    metrics_at,
)

warnings.filterwarnings("ignore")


def score_frame(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    data = frame[features].copy()
    for column in features:
        if column in LIFECYCLE_CAT:
            data[column] = data[column].astype("category")
    return model.predict_proba(data)[:, 1]


def main() -> None:
    data = load_lifecycle()
    train = data["split"] == "train"
    shadow = data["split"] == "shadow"

    champion = fit_lightgbm(data, train, LIFECYCLE_ALL)

    correct = score_frame(champion, data.loc[shadow], LIFECYCLE_ALL)

    logged_frame = data.loc[shadow, LIFECYCLE_ALL].copy()
    logged_frame["monthly_fee"] = data.loc[shadow, "monthly_fee_logged"].to_numpy()
    logged = score_frame(champion, logged_frame, LIFECYCLE_ALL)

    fixed_frame = data.loc[shadow, LIFECYCLE_ALL].copy()
    fixed_frame["monthly_fee"] = (
        data.loc[shadow, "monthly_fee_logged"].to_numpy() * 1000.0
    )
    fixed = score_frame(champion, fixed_frame, LIFECYCLE_ALL)

    y_shadow = data.loc[shadow, "churn"]
    correct_metrics = metrics_at(y_shadow, correct)
    logged_metrics = metrics_at(y_shadow, logged)
    fixed_metrics = metrics_at(y_shadow, fixed)

    print(f"Shadow: {shadow.sum()} запросов, churn={y_shadow.mean():.3f}")
    print(
        f"monthly_fee median: correct={data.loc[shadow, 'monthly_fee'].median():.2f}, "
        f"logged={data.loc[shadow, 'monthly_fee_logged'].median():.4f}, "
        f"ratio={data.loc[shadow, 'monthly_fee'].median() / data.loc[shadow, 'monthly_fee_logged'].median():.0f}"
    )
    print()
    for name, proba, metrics in [
        ("correct fee", correct, correct_metrics),
        ("logged fee /1000", logged, logged_metrics),
        ("fixed *1000", fixed, fixed_metrics),
    ]:
        print(
            f"{name:20} AUC={metrics['auc']:.3f}  recall@0.5={metrics['recall']:.3f}  "
            f"mean_pred={proba.mean():.3f}  cost={metrics['cost']:,.0f}"
        )

    assert logged_metrics["auc"] < correct_metrics["auc"] - 0.02
    assert logged_metrics["recall"] < 0.10
    assert correct_metrics["recall"] > 0.20
    assert logged.mean() < 0.10 < correct.mean()
    assert abs(fixed_metrics["auc"] - correct_metrics["auc"]) < 0.01

    print(
        "\nВывод: модель на train видела monthly_fee в рублях, а online-пайплайн "
        "записал тысячи. AUC падает умеренно, но средняя вероятность и recall "
        "рушатся: при пороге 0.5 модель почти никого не отправляет на проверку. "
        "Лечится не переобучением, а контрактом признака: единицы, схема, "
        "проверка диапазона до инференса."
    )


if __name__ == "__main__":
    main()
