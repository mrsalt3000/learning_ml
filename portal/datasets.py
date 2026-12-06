"""Метаданные датасетов и предпросмотр для страницы «Данные»."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"

DATASETS = [
    {
        "id": "churn",
        "file": "churn.csv",
        "title": "Отток клиентов",
        "rows": "12 000",
        "target": "churned · 21.8%",
        "role": "бинарная классификация, дисбаланс, метрики, деревья, бустинги",
        "accent": "sky",
        "traps": [
            "post-outcome cancellation_reason / exit_survey_score / account_closed_date",
            "high-cardinality city и agent_id",
            "пропуски в age, payment_method, usage",
        ],
    },
    {
        "id": "credit",
        "file": "credit_default.csv",
        "title": "Кредитный дефолт",
        "rows": "20 000",
        "target": "defaulted · 9.8%",
        "role": "калибровка, стоимость ошибки, CV, регуляризация, SHAP, target encoding",
        "accent": "amber",
        "traps": [
            "client_default_rate — агрегат по target",
            "повторные заявки одного клиента",
            "12 шумовых колонок noise_*",
            "временной дрейф 8.6% → 11.0%",
        ],
    },
    {
        "id": "fraud",
        "file": "fraud.csv",
        "title": "Мошенничество",
        "rows": "50 000",
        "target": "fraud · 0.70%",
        "role": "ROC-AUC vs PR-AUC, порог, стоимость ложных срабатываний",
        "accent": "rose",
        "traps": [
            "сильный дисбаланс: baseline PR = prevalence",
            "пропуски device_risk_score",
            "порог 0.5 почти не ловит мошенничество",
        ],
    },
    {
        "id": "rfm",
        "file": "customers_rfm.csv",
        "title": "RFM-клиенты",
        "rows": "4 000",
        "target": "5 латентных сегментов",
        "role": "KMeans, масштаб, выбор k, сегментация",
        "accent": "violet",
        "traps": [
            "monetary_total в сотнях тысяч против долей",
            "тяжёлый хвост и 18 выбросов",
            "истинные сегменты только в _ground_truth",
        ],
    },
    {
        "id": "students",
        "file": "students_scores.csv",
        "title": "Студенты",
        "rows": "1 500",
        "target": "track · 3 класса",
        "role": "PCA, мультикласс, PCA + классификатор",
        "accent": "green",
        "traps": [
            "коррелированные блоки предметов",
            "разные шкалы: gpa 0–4, study_hours 0–45",
            "20 выбросов и пропуски в трёх предметах",
        ],
    },
    {
        "id": "delivery",
        "file": "delivery_points.csv",
        "title": "Точки доставки",
        "rows": "2 440",
        "target": "4 района + кольцо + шум",
        "role": "DBSCAN, плотность, шум, сравнение с KMeans",
        "accent": "cyan",
        "traps": [
            "кольцо, которое KMeans режет на дуги",
            "равномерный шум 4%",
            "eps/min_samples нужно выбирать по k-distance",
        ],
    },
    {
        "id": "lifecycle",
        "file": "lifecycle_stream.csv",
        "title": "Жизненный цикл",
        "rows": "32 000",
        "target": "churn · 20.3%",
        "role": "CRISP-DM, offline/online, shadow, canary, A/B, drift, monitoring",
        "accent": "orange",
        "traps": [
            "monthly_fee_logged в тысячах в неделях 9–10",
            "exit_survey_score — post-outcome утечка только в offline",
            "data drift в неделях 11–13 и concept drift с 14-й",
            "метки churn созревают через 2 недели",
        ],
    },
]


@lru_cache(maxsize=None)
def dataset_preview(file_name: str) -> dict:
    import pandas as pd

    frame = pd.read_csv(DATA_DIR / file_name)
    preview = (
        frame.head(7)
        .fillna("—")
        .astype(str)
        .to_dict(orient="records")
    )
    columns = [
        {
            "name": column,
            "dtype": str(frame[column].dtype),
            "missing": round(float(frame[column].isna().mean()) * 100, 1),
        }
        for column in frame.columns
    ]
    return {
        "rows": len(frame),
        "columns": columns,
        "preview": preview,
        "preview_columns": list(frame.columns),
    }


def dataset_card(meta: dict) -> dict:
    info = dataset_preview(meta["file"])
    return {
        **meta,
        "actual_rows": info["rows"],
        "columns": info["columns"],
        "preview": info["preview"],
        "preview_columns": info["preview_columns"],
    }
