"""M5-T04. Canary и A/B: champion (legacy scorecard) против challenger."""

from __future__ import annotations

import warnings

import pandas as pd

from lifecycle_common import (
    LIFECYCLE_ALL,
    LIFECYCLE_LEGACY,
    bootstrap_auc_diff,
    fit_lightgbm,
    fit_logistic,
    load_lifecycle,
    metrics_at,
    score_lightgbm,
    score_logistic,
)

warnings.filterwarnings("ignore")

SLA_P95_MS = 100
FN_COST = 5000
FP_COST = 200


def main() -> None:
    data = load_lifecycle()
    train = data["split"] == "train"
    canary = data["split"] == "canary"
    ab = data["split"] == "ab"

    champion = fit_logistic(data, train, LIFECYCLE_LEGACY)
    challenger = fit_lightgbm(data, data["week"] <= 10, LIFECYCLE_ALL)

    print("Canary (недели 11–12):")
    canary_rows = []
    for group in ["champion", "challenger"]:
        mask = canary & (data["group"] == group)
        y = data.loc[mask, "churn"]
        if group == "champion":
            proba = score_logistic(champion, data, mask, LIFECYCLE_LEGACY)
        else:
            proba = score_lightgbm(challenger, data, mask, LIFECYCLE_ALL)
        metrics = metrics_at(y, proba, 0.5, FN_COST, FP_COST)
        canary_rows.append(
            {
                "group": group,
                "n": int(mask.sum()),
                "auc": metrics["auc"],
                "recall": metrics["recall"],
                "error_rate": data.loc[mask, "error"].mean(),
                "p95_latency_ms": data.loc[mask, "latency_ms"].quantile(0.95),
            }
        )
    canary_report = pd.DataFrame(canary_rows).set_index("group").round(4)
    print(canary_report.to_string())

    week12 = (data["week"] == 12) & (data["group"] == "challenger")
    week12_error = data.loc[week12, "error"].mean()
    print(f"\nChallenger, неделя 12: error_rate={week12_error:.3f} (n={int(week12.sum())})")

    print("\nA/B (недели 13–14):")
    y_ab = data.loc[ab, "churn"].to_numpy()
    p_champion = score_logistic(champion, data, ab, LIFECYCLE_LEGACY)
    p_challenger = score_lightgbm(challenger, data, ab, LIFECYCLE_ALL)
    champ_metrics = metrics_at(y_ab, p_champion, 0.3, FN_COST, FP_COST)
    chal_metrics = metrics_at(y_ab, p_challenger, 0.3, FN_COST, FP_COST)
    diff_mean, diff_low, diff_high = bootstrap_auc_diff(y_ab, p_champion, p_challenger)

    ab_report = pd.DataFrame(
        [
            {"model": "champion", **champ_metrics},
            {"model": "challenger", **chal_metrics},
        ]
    ).set_index("model")
    print(ab_report.round(4).to_string())
    print(
        f"\nAUC(challenger) − AUC(champion) = {diff_mean:+.3f}, "
        f"95% bootstrap CI [{diff_low:+.3f}; {diff_high:+.3f}]"
    )
    print(
        f"Latency p95: champion={data.loc[ab & (data['group'] == 'champion'), 'latency_ms'].quantile(0.95):.1f} ms, "
        f"challenger={data.loc[ab & (data['group'] == 'challenger'), 'latency_ms'].quantile(0.95):.1f} ms"
    )

    canary_champion_error = canary_report.loc["champion", "error_rate"]
    canary_challenger_error = canary_report.loc["challenger", "error_rate"]
    canary_challenger_p95 = canary_report.loc["challenger", "p95_latency_ms"]

    print("\nРешение:")
    print(
        "  • canary: challenger даёт ошибку выше gate и всплеск на неделе 12 — "
        "пауза, чинить сервер/фичу, не расширять трафик."
    )
    print(
        "  • A/B: challenger лучше по AUC и стоимости, latency в SLA; "
        "после устранения canary-бага — промоутить, champion оставить для rollback."
    )

    assert chal_metrics["auc"] > champ_metrics["auc"] + 0.02
    assert diff_low > 0
    assert chal_metrics["cost"] < champ_metrics["cost"]
    assert canary_challenger_error > 0.01 and canary_champion_error < 0.005
    assert week12_error > 0.02
    assert canary_challenger_p95 < SLA_P95_MS


if __name__ == "__main__":
    main()
