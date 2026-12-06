"""M4-T02. PCA: сколько дисперсии, какие нагрузки и что значит PC1/PC2."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from common import ARTIFACTS, STUDENT_FEATURES, load

warnings.filterwarnings("ignore")


def main() -> None:
    students = load("students_scores.csv")
    X = students[STUDENT_FEATURES]
    X_scaled = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(X)
    )

    pca = PCA().fit(X_scaled)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    n90 = int(np.argmax(cumulative >= 0.90) + 1)

    print("Доля объяснённой дисперсии:")
    for i, (share, total) in enumerate(zip(explained[:8], cumulative[:8]), start=1):
        print(f"  PC{i}: {share:.3f}  (накопленно {total:.3f})")
    print(f"Компонент для 90% дисперсии: {n90}")

    loadings = pd.DataFrame(
        pca.components_[:4].T,
        index=STUDENT_FEATURES,
        columns=["PC1", "PC2", "PC3", "PC4"],
    ).round(2)
    print("\nНагрузки первых четырёх компонент:")
    print(loadings.to_string())

    scores = pca.transform(X_scaled)
    colors = {"STEM": "#2563eb", "Humanities": "#dc2626", "Mixed": "#6b7280"}
    fig, ax = plt.subplots(figsize=(6, 5))
    for track, color in colors.items():
        mask = students["track"].to_numpy() == track
        ax.scatter(
            scores[mask, 0],
            scores[mask, 1],
            s=12,
            alpha=0.55,
            color=color,
            label=track,
        )
    ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
    ax.set_title("Студенты в пространстве PC1–PC2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m4_t02_pca_biplot.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, len(explained) + 1), explained, alpha=0.7, label="доля")
    ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o", color="black", label="накопленно")
    ax.axhline(0.90, color="green", linestyle="--", label="90%")
    ax.set_xlabel("Компонента")
    ax.set_ylabel("Доля дисперсии")
    ax.set_title("Scree plot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m4_t02_scree.png", dpi=140)
    plt.close(fig)

    assert explained[0] > 0.30
    assert explained[0] + explained[1] > 0.50
    assert 6 <= n90 <= 9
    assert loadings.loc[["math", "physics", "programming"], "PC1"].min() > 0.35
    assert loadings.loc[["history", "literature", "art"], "PC2"].min() > 0.40

    print(
        "\nВывод: PC1 — общая «STEM-сила» (math/physics/programming), PC2 — "
        "гуманитарный контраст (history/literature/art). 2 компоненты "
        "объясняют 53%, для 90% нужно 8 из 13. PCA — это поворот осей, "
        "а не выбор признаков: каждая компонента смешивает все исходные "
        "предметы, и интерпретировать её надо по нагрузкам."
    )
    print(f"Графики: {ARTIFACTS / 'm4_t02_pca_biplot.png'}, "
          f"{ARTIFACTS / 'm4_t02_scree.png'}")


if __name__ == "__main__":
    main()
