"""M4-T01. KMeans и масштаб: почему без log1p+scale сегменты бессмысленны."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from common import ARTIFACTS, DATA, RFM_FEATURES, load

warnings.filterwarnings("ignore")


def main() -> None:
    rfm = load("customers_rfm.csv")
    truth = (
        pd.read_csv(DATA / "_ground_truth" / "rfm_segments.csv")
        .set_index("customer_id")
        .loc[rfm["customer_id"]]
        .reset_index()
    )
    y_true = truth["true_segment"]

    variants = {
        "raw": rfm[RFM_FEATURES].to_numpy(),
        "StandardScaler": StandardScaler().fit_transform(rfm[RFM_FEATURES]),
        "log1p + StandardScaler": StandardScaler().fit_transform(
            np.log1p(rfm[RFM_FEATURES].clip(lower=0))
        ),
    }

    rows = []
    labels_by_variant = {}
    for name, X in variants.items():
        model = KMeans(n_clusters=5, n_init=10, random_state=42).fit(X)
        labels = model.labels_
        labels_by_variant[name] = labels
        sizes = np.bincount(labels)
        rows.append(
            {
                "variant": name,
                "silhouette": silhouette_score(X, labels),
                "ARI vs truth": adjusted_rand_score(y_true, labels),
                "largest_cluster_share": sizes.max() / sizes.sum(),
                "clusters": len(sizes),
            }
        )

    report = pd.DataFrame(rows).set_index("variant").round(3)
    print(report.to_string())

    best_labels = labels_by_variant["log1p + StandardScaler"]
    profile = (
        rfm.assign(cluster=best_labels)
        .groupby("cluster")[RFM_FEATURES]
        .median()
        .round(1)
    )
    profile["customers"] = pd.Series(best_labels).value_counts().sort_index()
    print("\nПрофили log1p+scale, k=5:")
    print(profile.to_string())

    raw = report.loc["raw"]
    log = report.loc["log1p + StandardScaler"]
    assert raw["largest_cluster_share"] > 0.50
    assert log["ARI vs truth"] > raw["ARI vs truth"] + 0.30
    assert log["largest_cluster_share"] < 0.35
    assert log["silhouette"] > 0.25

    # heatmap профилей (z-score по колонкам, чтобы разные шкалы были видны)
    z = (profile[RFM_FEATURES] - profile[RFM_FEATURES].mean()) / profile[RFM_FEATURES].std()
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(z.to_numpy(), cmap="RdBu_r", aspect="auto", vmin=-2, vmax=2)
    ax.set_xticks(range(len(RFM_FEATURES)))
    ax.set_xticklabels(RFM_FEATURES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(profile)))
    ax.set_yticklabels([f"cluster {i}" for i in profile.index])
    ax.set_title("Профили сегментов (z-score медиан)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m4_t01_segment_profiles.png", dpi=140)
    plt.close(fig)

    print(
        "\nВывод: в raw-пространстве monetary (сотни тысяч) задаёт расстояние: "
        "64% клиентов падают в один cluster, ARI 0.24. Стандартизация "
        "выравнивает масштабы, но тяжёлый хвост monetary всё ещё тянет "
        "центроиды; log1p сжимает хвост, и KMeans находит 5 осмысленных "
        "сегментов (ARI 0.89). Масштабирование — часть модели, а не "
        "косметика."
    )
    print(f"График: {ARTIFACTS / 'm4_t01_segment_profiles.png'}")


if __name__ == "__main__":
    main()
