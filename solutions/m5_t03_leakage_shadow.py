"""M5-T03. Утечка post-outcome и shadow: offline 1.0, online 0.46."""

from __future__ import annotations

import warnings

import pandas as pd

from lifecycle_common import (
    LIFECYCLE_ALL,
    LIFECYCLE_LEAK,
    fit_lightgbm,
    load_lifecycle,
    metrics_at,
    score_lightgbm,
)

warnings.filterwarnings("ignore")


def main() -> None:
    data = load_lifecycle()
    train = data["split"] == "train"
    validation = data["split"] == "validation"
    shadow = data["split"] == "shadow"

    clean = fit_lightgbm(data, train, LIFECYCLE_ALL)
    leaky = fit_lightgbm(data, train, LIFECYCLE_ALL + LIFECYCLE_LEAK)

    rows = []
    for name, model, features in [
        ("clean", clean, LIFECYCLE_ALL),
        ("+ exit_survey_score", leaky, LIFECYCLE_ALL + LIFECYCLE_LEAK),
    ]:
        for split_name, mask in [
            ("validation", validation),
            ("shadow", shadow),
        ]:
            proba = score_lightgbm(model, data, mask, features)
            metrics = metrics_at(data.loc[mask, "churn"], proba)
            rows.append(
                {
                    "model": name,
                    "period": split_name,
                    "auc": metrics["auc"],
                    "recall": metrics["recall"],
                    "mean_pred": proba.mean(),
                }
            )

    report = pd.DataFrame(rows).set_index(["model", "period"]).round(3)
    print(report.to_string())

    missing = (
        data.assign(has_survey=data["exit_survey_score"].notna())
        .groupby(["split", "churn"])["has_survey"]
        .mean()
        .round(3)
    )
    print("\nДоля непустого exit_survey_score:")
    print(missing.loc[["train", "validation", "shadow"]].to_string())

    leaky_validation = report.loc[("+ exit_survey_score", "validation"), "auc"]
    leaky_shadow = report.loc[("+ exit_survey_score", "shadow"), "auc"]
    clean_shadow = report.loc[("clean", "shadow"), "auc"]
    clean_validation = report.loc[("clean", "validation"), "auc"]

    assert leaky_validation > 0.97
    assert leaky_shadow < 0.65
    assert clean_validation > 0.75 and clean_shadow > 0.75
    assert abs(clean_validation - clean_shadow) < 0.06

    print(
        "\nВывод: exit_survey_score заполняется только после оттока и только "
        "в offline-периоде. Дерево выучило не риск, а факт заполнения: "
        "validation AUC 1.0. В shadow признак недоступен, и AUC падает до 0.46. "
        "Shadow-контур поймал утечку до пользователей; модель не промоутим, "
        "признак удаляем, дальше — повторный shadow и canary."
    )


if __name__ == "__main__":
    main()
