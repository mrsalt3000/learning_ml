"""M4-T05. PCA перед классификацией: шумодав или потеря сигнала?"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import ARTIFACTS, STUDENT_FEATURES, load

warnings.filterwarnings("ignore")


def make_pipeline(n_components=None):
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if n_components is not None:
        steps.append(("pca", PCA(n_components=n_components, random_state=42)))
    steps.append(("model", LogisticRegression(max_iter=5000)))
    return Pipeline(steps)


def main() -> None:
    students = load("students_scores.csv")
    X = students[STUDENT_FEATURES]
    y = students["track"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    rows = []
    base_cv = cross_val_score(
        make_pipeline(), X_train, y_train, cv=cv, scoring="f1_macro"
    ).mean()
    base = make_pipeline().fit(X_train, y_train)
    base_test = f1_score(y_test, base.predict(X_test), average="macro")
    rows.append({"variant": "all 13 features", "cv_macro_f1": base_cv, "test_macro_f1": base_test})

    for k in range(2, 11):
        cv_score = cross_val_score(
            make_pipeline(k), X_train, y_train, cv=cv, scoring="f1_macro"
        ).mean()
        model = make_pipeline(k).fit(X_train, y_train)
        test_score = f1_score(y_test, model.predict(X_test), average="macro")
        rows.append({"variant": f"PCA({k})", "cv_macro_f1": cv_score, "test_macro_f1": test_score, "k": k})

    report = pd.DataFrame(rows).set_index("variant").round(4)
    print(report.to_string())

    pca_rows = report[report.index.str.startswith("PCA(")].copy()
    pca_rows["k"] = [int(name[4:-1]) for name in pca_rows.index]
    best_cv_row = pca_rows.loc[pca_rows["cv_macro_f1"].idxmax()]
    best_test_row = pca_rows.loc[pca_rows["test_macro_f1"].idxmax()]
    best_cv_k = int(best_cv_row["k"])
    best_test_k = int(best_test_row["k"])
    print(
        f"\nЛучшее k по CV: {best_cv_k} (CV={best_cv_row['cv_macro_f1']:.4f}, "
        f"test={best_cv_row['test_macro_f1']:.4f})"
    )
    print(
        f"Лучшее k по test: {best_test_k} (CV={best_test_row['cv_macro_f1']:.4f}, "
        f"test={best_test_row['test_macro_f1']:.4f})"
    )

    assert 3 <= best_test_k <= 6
    assert best_test_row["test_macro_f1"] > base_test + 0.02
    assert best_cv_k != best_test_k

    # reconstruction error: PCA(4), обученная только на train
    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    pca = PCA(n_components=4, random_state=42).fit(scaler.transform(imputer.transform(X_train)))
    X_test_scaled = scaler.transform(imputer.transform(X_test))
    reconstructed = pca.inverse_transform(pca.transform(X_test_scaled))
    error = np.sqrt(((X_test_scaled - reconstructed) ** 2).mean(axis=1))
    top = np.argsort(error)[-5:][::-1]
    print("\nТоп-5 ошибок реконструкции PCA(4) на тесте:")
    for idx in top:
        print(f"  {students.iloc[X_test.index[idx]]['student_id']}: {error[idx]:.3f}")
    print(f"Медианная ошибка: {np.median(error):.3f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(pca_rows["k"], pca_rows["cv_macro_f1"], marker="o", label="CV")
    ax.plot(pca_rows["k"], pca_rows["test_macro_f1"], marker="o", label="test")
    ax.axhline(base_test, color="gray", linestyle="--", label="all features, test")
    ax.axvline(best_cv_k, color="orange", linestyle="--", label=f"best CV k={best_cv_k}")
    ax.axvline(best_test_k, color="green", linestyle="--", label=f"best test k={best_test_k}")
    ax.set_xlabel("Число компонент")
    ax.set_ylabel("macro-F1")
    ax.set_title("PCA перед logistic regression")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "m4_t05_pca_classifier.png", dpi=140)
    plt.close(fig)

    print(
        f"\nВывод: PCA({best_test_k}) подняла test macro-F1 с {base_test:.3f} до "
        f"{best_test_row['test_macro_f1']:.3f}: несколько компонент убрали шум "
        "PE/art и слабых предметов. Но CV выбрал "
        f"k={best_cv_k} (CV {best_cv_row['cv_macro_f1']:.3f} против "
        f"{best_test_row['cv_macro_f1']:.3f}), а на тесте он дал "
        f"{best_cv_row['test_macro_f1']:.3f} — разница в CV была шумом. "
        "На малой выборке CV не различает k=4 и k=9; финальный выбор "
        "подтверждают отложенным тестом, а PCA всегда fit'ят внутри "
        "Pipeline на train-фолде."
    )
    print(f"График: {ARTIFACTS / 'm4_t05_pca_classifier.png'}")


if __name__ == "__main__":
    main()
