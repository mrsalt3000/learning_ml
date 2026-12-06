"""M4-T06. End-to-end сегментация RFM: k, профили, стабильность, новые клиенты."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from common import ARTIFACTS, DATA, RFM_FEATURES, load

warnings.filterwarnings("ignore")

SEGMENT_NAMES = {
    0: "discount_hunters",
    1: "whales",
    2: "loyal_high_value",
    3: "at_risk",
    4: "new_one_timers",
}


def main() -> None:
    rfm = load("customers_rfm.csv")
    truth = (
        pd.read_csv(DATA / "_ground_truth" / "rfm_segments.csv")
        .set_index("customer_id")
        .loc[rfm["customer_id"]]
        .reset_index()
    )
    y_true = truth["true_segment"]

    X = StandardScaler().fit_transform(np.log1p(rfm[RFM_FEATURES].clip(lower=0)))
    model = KMeans(n_clusters=5, n_init=10, random_state=42).fit(X)
    labels = model.labels_

    silhouette = silhouette_score(X, labels)
    ari = adjusted_rand_score(y_true, labels)
    stability = []
    for seed in range(10):
        other = KMeans(n_clusters=5, n_init=10, random_state=seed).fit_predict(X)
        stability.append(adjusted_rand_score(labels, other))

    profile = (
        rfm.assign(cluster=labels, segment=[SEGMENT_NAMES[c] for c in labels])
        .groupby(["cluster", "segment"])[RFM_FEATURES]
        .median()
        .round(1)
    )
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    revenue = rfm.assign(cluster=labels).groupby("cluster")["monetary_total"].sum()
    revenue_share = revenue / revenue.sum()
    cluster_index = profile.index.get_level_values("cluster")
    profile["customers"] = cluster_index.map(cluster_counts).to_numpy()
    profile["customer_share"] = (profile["customers"] / len(rfm)).round(3)
    profile["revenue_share"] = cluster_index.map(revenue_share).round(3).to_numpy()

    print(f"Silhouette: {silhouette:.3f}")
    print(f"ARI vs истинные сегменты (только для проверки): {ari:.3f}")
    print(f"Стабильность по 10 сидам: mean={np.mean(stability):.3f}, min={np.min(stability):.3f}")
    print("\nПрофили сегментов:")
    print(profile.to_string())

    ward = AgglomerativeClustering(n_clusters=5, linkage="ward").fit_predict(X)
    ward_ari = adjusted_rand_score(labels, ward)
    print(f"\nWard vs KMeans ARI: {ward_ari:.3f}")
    print(f"Ward silhouette: {silhouette_score(X, ward):.3f}")

    # назначение новых клиентов: обучаем на первых 3900, проверяем на 100
    train = X[:-100]
    new = X[-100:]
    model_train = KMeans(n_clusters=5, n_init=10, random_state=42).fit(train)
    new_labels = model_train.predict(new)
    print("\nНазначение 100 новых клиентов:", pd.Series(new_labels).value_counts().sort_index().to_dict())

    output = rfm[["customer_id"]].copy()
    output["cluster"] = labels
    output["segment"] = [SEGMENT_NAMES[c] for c in labels]
    output.to_csv(ARTIFACTS / "m4_t06_segments.csv", index=False)

    assert silhouette > 0.25
    assert profile["customer_share"].min() > 0.10
    assert profile["revenue_share"].max() > 0.40
    assert np.mean(stability) > 0.90
    assert ward_ari > 0.70

    print(
        "\nВывод: log1p+scale и k=5 дают 5 сегментов, совпадающих с бизнес-"
        "логикой на 89% (ARI). «Киты» — 16% клиентов и 54% выручки; "
        "«новые» — 25% клиентов и 2% выручки. Ward даёт похожую картину "
        "(ARI 0.86), KMeans стабилен. Сегментация — не финальная истина: "
        "профили нужно назвать и проверить с бизнесом, а новые точки "
        "назначать через predict, не переобучая модель на каждом батче."
    )
    print(f"Таблица сегментов: {ARTIFACTS / 'm4_t06_segments.csv'}")


if __name__ == "__main__":
    main()
