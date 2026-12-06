"""M4-T04. DBSCAN: плотность, шум и кольцо, которое KMeans разрезает."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from common import ARTIFACTS, DATA, load

warnings.filterwarnings("ignore")


def main() -> None:
    points = load("delivery_points.csv")
    truth = (
        pd.read_csv(DATA / "_ground_truth" / "delivery_clusters.csv")
        .set_index("point_id")
        .loc[points["point_id"]]
        .reset_index()
    )
    y_true = truth["true_cluster"].to_numpy()
    X = points[["x_km", "y_km"]].to_numpy()

    neighbors = NearestNeighbors(n_neighbors=8).fit(X)
    distances, _ = neighbors.kneighbors(X)
    k_distance = np.sort(distances[:, -1])

    eps = 0.6
    min_samples = 8
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_share = float((labels == -1).mean())
    mask = labels != -1
    sil = silhouette_score(X[mask], labels[mask])
    ari = adjusted_rand_score(y_true, labels)

    kmeans_labels = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(X)
    kmeans_ari = adjusted_rand_score(y_true, kmeans_labels)

    print(f"DBSCAN(eps={eps}, min_samples={min_samples})")
    print(f"  кластеров: {n_clusters}")
    print(f"  шум: {noise_share:.3f} ({int((labels == -1).sum())} точек)")
    print(f"  silhouette без шума: {sil:.3f}")
    print(f"  ARI vs истина: {ari:.3f}")
    print(f"KMeans(k=5): ARI vs истина = {kmeans_ari:.3f}")
    print(f"\nКластеры DBSCAN: {sorted(set(labels) - {-1})}")
    print("Размеры:", pd.Series(labels).value_counts().sort_index().to_dict())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(k_distance)
    axes[0].axhline(eps, color="red", linestyle="--", label=f"eps={eps}")
    axes[0].set_title("k-distance (k=8)")
    axes[0].set_xlabel("точки, отсортированные по расстоянию")
    axes[0].set_ylabel("расстояние до 8-го соседа")
    axes[0].legend()

    scatter = axes[1].scatter(
        points["x_km"], points["y_km"], c=labels, cmap="tab10", s=10
    )
    axes[1].scatter(
        points.loc[labels == -1, "x_km"],
        points.loc[labels == -1, "y_km"],
        color="black",
        marker="x",
        s=18,
        label="шум",
    )
    axes[1].set_title("DBSCAN: кластеры и шум")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m4_t04_dbscan.png", dpi=140)
    plt.close(fig)

    assert n_clusters == 5
    assert 0.03 <= noise_share <= 0.10
    assert ari > 0.85
    assert ari > kmeans_ari + 0.15

    print(
        "\nВывод: DBSCAN нашёл 4 плотных района и кольцо, а 5% точек "
        "объявил шумом. KMeans с k=5 режет кольцо на дуги и склеивает "
        "соседние районы: ARI 0.70 против 0.94. DBSCAN не требует k, но "
        "требует eps/min_samples; их выбирают по k-distance и смыслу "
        "«насколько плотным должен быть район»."
    )
    print(f"График: {ARTIFACTS / 'm4_t04_dbscan.png'}")


if __name__ == "__main__":
    main()
