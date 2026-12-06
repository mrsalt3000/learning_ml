"""M4-T03. Выбор k: silhouette vs бизнес-смысл vs стабильность."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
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
    X = StandardScaler().fit_transform(np.log1p(rfm[RFM_FEATURES].clip(lower=0)))

    rows = []
    labels_by_k = {}
    for k in range(2, 11):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        labels = model.labels_
        labels_by_k[k] = labels
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(X, labels),
                "davies_bouldin": davies_bouldin_score(X, labels),
                "calinski_harabasz": calinski_harabasz_score(X, labels),
                "ARI vs truth": adjusted_rand_score(y_true, labels),
            }
        )

    report = pd.DataFrame(rows).set_index("k").round(3)
    print(report.to_string())

    # стабильность k=5 по сидам
    stability = []
    base = labels_by_k[5]
    for seed in range(10):
        labels = KMeans(n_clusters=5, n_init=10, random_state=seed).fit_predict(X)
        stability.append(adjusted_rand_score(base, labels))
    print(f"\nСтабильность k=5 по 10 сидам: mean={np.mean(stability):.3f}, min={np.min(stability):.3f}")

    best_sil_k = int(report["silhouette"].idxmax())
    best_truth_k = int(report["ARI vs truth"].idxmax())
    print(f"Silhouette максимум при k={best_sil_k}; ARI с бизнес-разметкой — при k={best_truth_k}")

    profile = (
        rfm.assign(cluster=labels_by_k[5])
        .groupby("cluster")[RFM_FEATURES]
        .median()
        .round(1)
    )
    profile["customers"] = pd.Series(labels_by_k[5]).value_counts().sort_index()
    print("\nПрофили k=5:")
    print(profile.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(report.index, report["inertia"], marker="o")
    axes[0].set_title("Elbow: inertia")
    axes[0].set_xlabel("k")
    axes[1].plot(report.index, report["silhouette"], marker="o", label="silhouette")
    axes[1].set_title("Silhouette vs k")
    axes[1].set_xlabel("k")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m4_t03_k_selection.png", dpi=140)
    plt.close(fig)

    assert best_sil_k <= 4
    assert best_truth_k == 5
    assert np.mean(stability) > 0.90

    print(
        "\nВывод: silhouette любит k=4 (0.336), но истинная структура — 5 "
        "сегментов (ARI 0.89). Метрика измеряет компактность, а не "
        "полезность: 4 кластера склеивают «новых» и «скидочных» или "
        "«китов» и «лояльных». Решение принимают по совокупности "
        "silhouette + стабильности + бизнес-профилей, а не по одной цифре."
    )
    print(f"График: {ARTIFACTS / 'm4_t03_k_selection.png'}")


if __name__ == "__main__":
    main()
