"""Сценарий пошаговой игры «Lifecycle Lab»."""

from __future__ import annotations

LIFECYCLE_STAGES = [
    {
        "id": "gate",
        "kicker": "День 1 · постановка",
        "title": "Модель готова. Можно в прод?",
        "situation": (
            "<p>Логистическая регрессия обучена на неделях 1–6. На validation "
            "ROC-AUC = 0.785. При пороге 0.5 recall = 0.278. Стоимость ошибок: "
            "FN = 5000, FP = 200.</p>"
        ),
        "metrics": [
            ("validation AUC", "0.785"),
            ("recall @ 0.5", "0.278"),
            ("dummy cost", "4.41 млн"),
        ],
        "choices": [
            {
                "text": "Запускаем: AUC выше 0.78 — этого достаточно.",
                "correct": False,
                "feedback": (
                    "AUC — не единственный gate. При пороге 0.5 модель ловит "
                    "только 27.8% отточников; бизнес-стоимость не посчитана."
                ),
            },
            {
                "text": "Выбираем порог на validation, считаем cost и собираем артефакты CRISP-DM.",
                "correct": True,
                "feedback": (
                    "При пороге 0.30 recall = 0.562, cost = 2.04 млн против "
                    "4.41 млн у «все останутся». Gate PASS; артефакты этапов "
                    "зафиксированы."
                ),
            },
            {
                "text": "Переобучаем, пока AUC не станет 0.95.",
                "correct": False,
                "feedback": (
                    "AUC можно накрутить утечкой, но это не решит ни порог, "
                    "ни стоимость ошибок. Сначала — acceptance gate."
                ),
            },
        ],
        "task": "m5-t01",
    },
    {
        "id": "skew",
        "kicker": "День 7 · shadow",
        "title": "В shadow AUC упал, но не катастрофически",
        "situation": (
            "<p>Champion на shadow даёт AUC 0.723 вместо 0.778. Медиана "
            "<code>monthly_fee</code> offline — 58.8, online — 0.0588. "
            "Recall@0.5 падает с 0.296 до 0.034.</p>"
        ),
        "metrics": [
            ("AUC offline", "0.778"),
            ("AUC shadow", "0.723"),
            ("median fee", "58.8 → 0.0588"),
        ],
        "choices": [
            {
                "text": "Срочно переобучить модель на online-значениях.",
                "correct": False,
                "feedback": (
                    "Это не дрейф модели, а контракт признака: единицы "
                    "изменились в 1000 раз. Переобучение закрепит ошибку."
                ),
            },
            {
                "text": "Починить единицы monthly_fee, пересчитать shadow и сравнить.",
                "correct": True,
                "feedback": (
                    "После ×1000 AUC снова 0.778, recall 0.296, cost "
                    "2.97 млн вместо 4.03 млн. Контракт признака восстановлен."
                ),
            },
            {
                "text": "Игнорировать: AUC упал всего на 0.055.",
                "correct": False,
                "feedback": (
                    "Средняя вероятность падает с 0.208 до 0.069, и модель "
                    "почти перестаёт отправлять клиентов на проверку. Это "
                    "не «почти нормально»."
                ),
            },
        ],
        "task": "m5-t02",
    },
    {
        "id": "leak",
        "kicker": "День 14 · утечка",
        "title": "Offline AUC 1.0 — это подозрительно",
        "situation": (
            "<p>Модель с <code>exit_survey_score</code> даёт validation AUC "
            "1.000. В shadow тот же признак недоступен: AUC падает до 0.458, "
            "средняя вероятность — до нуля.</p>"
        ),
        "metrics": [
            ("leaky validation", "1.000"),
            ("leaky shadow", "0.458"),
            ("clean shadow", "0.778"),
        ],
        "choices": [
            {
                "text": "Промоутить leaky-модель: 1.0 — лучший результат.",
                "correct": False,
                "feedback": (
                    "1.0 — красный флаг. Признак заполняется после оттока; "
                    "в проде его нет, и модель не работает."
                ),
            },
            {
                "text": "Удалить exit_survey_score, повторить shadow и не промоутить leaky.",
                "correct": True,
                "feedback": (
                    "Clean-модель держит 0.776–0.778 offline и online. "
                    "Утечка поймана shadow-контуром до пользователей."
                ),
            },
            {
                "text": "Оставить признак, но поставить порог выше.",
                "correct": False,
                "feedback": (
                    "Порог не лечит недоступность признака. В shadow его "
                    "просто нет — модель всё равно развалится."
                ),
            },
        ],
        "task": "m5-t03",
    },
    {
        "id": "canary",
        "kicker": "День 21 · canary",
        "title": "Challenger лучше по AUC, но сыпет ошибками",
        "situation": (
            "<p>Canary 10%: challenger AUC 0.800 против 0.744 у champion. "
            "Но error rate 1.39% против 0.14%, а на неделе 12 — 3.0%. "
            "p95 latency 83 мс при SLA 100 мс.</p>"
        ),
        "metrics": [
            ("canary AUC", "0.800 vs 0.744"),
            ("error rate", "1.39% vs 0.14%"),
            ("week 12", "3.0%"),
        ],
        "choices": [
            {
                "text": "Расширить challenger на 100%: AUC же выше.",
                "correct": False,
                "feedback": (
                    "Guardrail важнее среднего AUC. Ошибка 3% — это "
                    "пользователи, которые не получили прогноз."
                ),
            },
            {
                "text": "Остановить расширение canary, разобрать ошибку сервера/фичи.",
                "correct": True,
                "feedback": (
                    "Модель может быть хорошей, а баг — инфраструктурным. "
                    "Сначала фикс, потом повторный canary и A/B."
                ),
            },
            {
                "text": "Откатить challenger навсегда.",
                "correct": False,
                "feedback": (
                    "Один всплеск ошибок не доказывает, что модель плохая. "
                    "Нужно отделить баг сервера от качества модели."
                ),
            },
        ],
        "task": "m5-t04",
    },
    {
        "id": "ab",
        "kicker": "День 28 · A/B",
        "title": "Кто побеждает: champion или challenger?",
        "situation": (
            "<p>A/B 50/50, недели 13–14. Champion AUC 0.732, challenger "
            "0.773; разница +0.041, bootstrap 95% CI [0.026; 0.055]. "
            "Cost@0.3: 1.79 млн против 1.42 млн. Latency p95 83 мс < 100 мс.</p>"
        ),
        "metrics": [
            ("AUC diff", "+0.041"),
            ("95% CI", "[0.026; 0.055]"),
            ("cost", "1.79 → 1.42 млн"),
        ],
        "choices": [
            {
                "text": "Оставить champion: он дольше в проде.",
                "correct": False,
                "feedback": (
                    "Старость — не аргумент. Challenger выигрывает по AUC, "
                    "CI не включает 0, стоимость ниже, latency в SLA."
                ),
            },
            {
                "text": "Промоутить challenger после фикса canary-бага, champion — для rollback.",
                "correct": True,
                "feedback": (
                    "Это решение по совокупности: качество + стоимость + "
                    "guardrail. Rollback-план обязателен."
                ),
            },
            {
                "text": "Ждать ещё месяц: вдруг разница исчезнет.",
                "correct": False,
                "feedback": (
                    "CI уже исключает 0. Дальше можно терять деньги на "
                    "champion; вопрос не в ожидании, а в rollout-плане."
                ),
            },
        ],
        "task": "m5-t04",
    },
    {
        "id": "drift",
        "kicker": "День 35 · дрейф",
        "title": "PSI высокий, но AUC держится. Это дрейф?",
        "situation": (
            "<p>Недели 11–13: PSI support 0.455, fee 0.256, AUC 0.807, "
            "calibration gap 0.002. Неделя 14: PSI 0.002/0.006, AUC 0.684, "
            "gap +0.127. Метки 15–16 ещё не созрели.</p>"
        ),
        "metrics": [
            ("week 11 PSI", "0.455"),
            ("week 11 AUC", "0.807"),
            ("week 14 AUC", "0.684"),
        ],
        "choices": [
            {
                "text": "Это только data drift: PSI высокий.",
                "correct": False,
                "feedback": (
                    "Высокий PSI — только на 11–13, и там AUC/калибровка в "
                    "норме. На 14-й PSI низкий, а качество падает."
                ),
            },
            {
                "text": "Это только concept drift: на 14-й PSI низкий.",
                "correct": False,
                "feedback": (
                    "На 14-й действительно concept drift, но на 11–13 был "
                    "data drift. Ответ «только concept» неполный."
                ),
            },
            {
                "text": "Сначала data drift (11–13), затем concept drift (14+).",
                "correct": True,
                "feedback": (
                    "11–13: признаки уехали, зависимость та же — калибровка "
                    "в норме. 14: признаки вернулись, зависимость изменилась — "
                    "AUC 0.684, gap 0.127."
                ),
            },
        ],
        "task": "m5-t05",
    },
    {
        "id": "retrain",
        "kicker": "День 42 · решение",
        "title": "Retrain, rollback или подождать?",
        "situation": (
            "<p>Есть алерты: pipeline_unit (9–10), data_drift (11–13), "
            "canary_error (12), concept_drift (14). Метки созрели по 14-ю "
            "неделю; 15–16 ещё без меток. Canary-баг исправлен.</p>"
        ),
        "metrics": [
            ("labels", "по 14-ю"),
            ("concept drift", "с 14-й"),
            ("canary", "фикс готов"),
        ],
        "choices": [
            {
                "text": "Обучить на всех данных, включая 15–16 без меток.",
                "correct": False,
                "feedback": (
                    "У 15–16 нет target. Обучение на них — это гадание и "
                    "новая утечка."
                ),
            },
            {
                "text": "Сразу rollback и ничего не переобучать.",
                "correct": False,
                "feedback": (
                    "Rollback нужен как страховка, но концепция изменилась — "
                    "без retrain модель не восстановится."
                ),
            },
            {
                "text": "Retrain на метках по 14-ю, shadow → canary → A/B, champion — для rollback.",
                "correct": True,
                "feedback": (
                    "Правильная последовательность: исправленный pipeline, "
                    "метки по 14-ю, shadow, canary, A/B; 15–16 — только proxy "
                    "до созревания меток."
                ),
            },
        ],
        "task": "m5-t06",
    },
]
