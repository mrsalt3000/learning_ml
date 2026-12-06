# Data Dictionary

Все датасеты синтетические и воспроизводимые. Генератор:
`datasets/make_datasets.py`, seed `20261205`. Повторный запуск перезаписывает
CSV теми же значениями.

```bash
.venv/bin/python datasets/make_datasets.py
```

Общие правила:

- `*_id`, `application_id`, `customer_id`, `student_id`, `point_id` — идентификаторы,
  не признаки модели (кроме учебных задач про утечку ID).
- `datasets/_ground_truth/` — истинная разметка для проверки кластеризации.
  В обучении не используется.
- Пропуски в CSV — обычные `NaN`; строка `"No internet"` — это категория,
  а не пропуск.

---

## 1. `churn.csv`

**12 000 строк, 20 колонок. Target `churned` = 21.84%.**
Задача: предсказать отток клиента телекома.

| Колонка | Тип | Смысл / ловушка |
|---|---|---|
| `customer_id` | str | ID, уникальный; в модель не включать |
| `signup_date` | date | дата регистрации; можно считать tenure |
| `age` | float | 18–85, 2.1% пропусков |
| `city` | str | 50 городов; high-cardinality |
| `agent_id` | str | 200 агентов; high-cardinality |
| `contract_type` | str | `month-to-month` / `one_year` / `two_year` |
| `internet_service` | str | `DSL` / `Fiber` / `No internet` |
| `payment_method` | str | 4 способа, 2.9% пропусков |
| `num_services` | int | 1–6 |
| `monthly_fee` | float | 15–140 |
| `tenure_months` | int | 0–72 |
| `support_tickets_90d` | int | 0–12 |
| `last_login_days_ago` | int | 0–90 |
| `avg_monthly_usage_gb` | float | 8.0% пропусков |
| `autopay`, `paperless` | 0/1 | |
| `cancellation_reason` | str | **post-outcome**: заполнен у 98% ушедших |
| `exit_survey_score` | float | **post-outcome**: 1–5, только после оттока |
| `account_closed_date` | date | **post-outcome**: дата закрытия |
| `churned` | 0/1 | target |

**Сигнал.** Зависит от contract, tenure, support, last_login, internet, payment,
city/agent risk и нескольких взаимодействий. Логистическая регрессия даёт
ROC-AUC ≈ 0.822, HistGradientBoosting ≈ 0.807–0.814.

**Ловушки.**

- `cancellation_reason`, `exit_survey_score`, `account_closed_date` заполняются
  после события. С ними AUC ≈ 0.999 — это утечка.
- `city` и `agent_id` имеют высокую кардинальность: impurity importance
  завышает их, permutation — почти ноль.
- Пропуски `avg_monthly_usage_gb` и `payment_method` не связаны с target
  (MCAR); `age` — 2.1% MCAR.

**Задачи:** m1-t01, m2-t01, m2-t02, m3-t01, m3-t03, m3-t04.

---

## 2. `credit_default.csv`

**20 000 заявок, 6 592 клиента, 34 колонки. Target `defaulted` = 9.85%.**
Задача: предсказать дефолт по заявке.

Структура: у одного клиента 1–6 заявок (в среднем 3.03). Клиентские признаки
(`age`, `income`, `region`, `credit_score`, `has_mortgage`, `dependents`)
повторяются; заявочные (`loan_amount`, `term_months`, `interest_rate`,
`debt_to_income`, `purpose`, дата) меняются.

| Колонка | Тип | Смысл / ловушка |
|---|---|---|
| `application_id` | str | ID заявки |
| `client_id` | str | ID клиента; группа для GroupKFold |
| `application_date` | date | 2022-01-01 … 2024-12-31; временной дрейф |
| `age` | int | 18–75 |
| `region` | str | 10 регионов |
| `income` | float | 15k–400k, 4.0% пропусков |
| `dependents` | int | 0–4 |
| `employment_years` | float | 0–40, 5.9% пропусков |
| `credit_score` | float | 300–850 |
| `loan_amount` | float | 10k–2M |
| `term_months` | int | 6–60 |
| `interest_rate` | float | 6–38%; зависит от score/dti |
| `purpose` | str | 6 целей |
| `num_open_loans` | int | 0–9 |
| `debt_to_income` | float | 0.02–0.95, 3.0% пропусков |
| `delinquencies_12m` | int | 0–7 |
| `has_mortgage` | 0/1 | |
| `loan_to_income` | float | loan_amount / income |
| `income_per_capita` | float | income / (dependents+1), 4.0% пропусков |
| `region_avg_income` | int | средний доход региона |
| `noise_01` … `noise_12` | float | чистый N(0,1), не сигнал |
| `client_default_rate` | float | **утечка**: средний target по всем заявкам клиента, включая текущую |
| `defaulted` | 0/1 | target |

**Сигнал.** Основные драйверы: credit_score, dti, delinquencies, interest_rate,
purpose, client_risk, год. Логистическая регрессия — ROC-AUC ≈ 0.884;
LightGBM ≈ 0.865.

**Дрейф.** Доля дефолта по годам: 2022 — 8.56%, 2023 — 9.98%, 2024 — 11.01%.
TimeSeriesSplit поэтому даёт более низкий и честный score.

**Ловушки.**

- `client_default_rate` посчитан по target всех заявок клиента. С ним AUC ≈ 0.969.
  Для клиента с одной заявкой он равен target. В модель не включать.
- `noise_*` — случайные колонки; L1 может их обнулить, L2 — нет.
- Повторные заявки одного клиента: случайный split по строкам проверяет на тех
  же клиентах. Для честной оценки — GroupKFold по `client_id`.
- `client_id` как признак — ID-утечка; target encoding по нему требует OOF и
  group-aware split.

**Задачи:** m1-t02, m1-t04, m1-t05, m2-t03, m2-t04, m2-t05, m2-t06, m3-t02,
m3-t05, m3-t06.

---

## 3. `fraud.csv`

**50 000 транзакций, 14 колонок. Target `fraud` = 0.704% (352 мошенничества).**
Задача: ранжировать транзакции по риску.

| Колонка | Тип | Смысл |
|---|---|---|
| `transaction_id` | str | ID |
| `timestamp` | datetime | 2024 год |
| `amount` | float | 50–20 000 |
| `hour` | int | 0–23 |
| `merchant_category` | str | 8 категорий |
| `country` | str | 15 стран, есть high-risk |
| `card_present` | 0/1 | |
| `velocity_24h` | int | 0–25 |
| `days_since_last_txn` | int | 0–120 |
| `device_risk_score` | float | 0–1, 5.1% пропусков |
| `account_age_days` | int | 0–4000 |
| `prior_chargebacks` | int | 0–6 |
| `is_weekend` | 0/1 | |
| `fraud` | 0/1 | target |

**Сигнал.** device_risk_score, card_present, country, account_age, velocity,
prior_chargebacks. Логистическая регрессия: ROC-AUC ≈ 0.938, PR-AUC ≈ 0.276.
Baseline PR = prevalence = 0.0071.

**Ловушки.**

- ROC-AUC выглядит отлично, но PR-AUC в 39 раз выше baseline — всё ещё мало для
  «ловить всё»: precision/recall при 0.5 низкие.
- `device_risk_score` имеет пропуски; медиана — не единственный вариант,
  можно добавить индикатор пропуска.
- Класс сильно несбалансирован: accuracy бесполезна, threshold 0.5 не оптимален.

**Задачи:** m1-t03.

---

## 4. `customers_rfm.csv`

**4 000 клиентов, 13 колонок. Target нет.**
Задача: сегментация RFM.

| Колонка | Тип | Смысл |
|---|---|---|
| `customer_id` | str | ID |
| `recency_days` | int | 1–365 |
| `frequency_orders` | int | 1–58 |
| `monetary_total` | float | 680–1.1M |
| `avg_order_value` | float | monetary / frequency |
| `discount_share` | float | 0–1 |
| `returns_rate` | float | 0–1 |
| `sessions_30d` | int | 0–49 |
| `support_contacts` | int | 0–11 |
| `tenure_days` | int | 20–2003 |
| `orders_per_month` | float | frequency / tenure |
| `city`, `channel` | str | 20 городов, 3 канала |

**Латентные сегменты** (5): `loyal_high_value`, `discount_hunters`,
`new_one_timers`, `at_risk_formerly_active`, `whales`. Истинная разметка —
`datasets/_ground_truth/rfm_segments.csv` (только проверка).

**Особенности.**

- Масштабы несопоставимы: `monetary_total` — сотни тысяч, `discount_share` — 0–1.
  KMeans на raw даёт 64% в одном кластере и ARI 0.237.
- Тяжёлый хвост monetary: 18 выбросов с суммой в 2.5–5× больше. `log1p` +
  StandardScaler даёт ARI 0.890 и 5 сбалансированных сегментов.
- `whales` — 15.9% клиентов и 53.7% выручки; `new_one_timers` — 25.2% клиентов
  и 2.0% выручки.

**Задачи:** m4-t01, m4-t03, m4-t06.

---

## 5. `students_scores.csv`

**1 500 студентов, 16 колонок. Target `track` (STEM / Humanities / Mixed).**
Задача: PCA, мультикласс, PCA + классификатор.

| Колонка | Тип | Смысл |
|---|---|---|
| `student_id` | str | ID |
| `math`, `physics`, `programming`, `statistics`, `databases` | float | 0–100, STEM-блок |
| `english` | float | 0–100, language |
| `history`, `literature`, `art` | float | 0–100, humanities-блок |
| `pe` | float | 0–100, слабый сигнал |
| `gpa` | float | 0–4 |
| `attendance_rate` | float | 0–1 |
| `study_hours_week` | float | 0–45 |
| `group` | str | 30 учебных групп |
| `track` | str | target, 3 класса |

**Скрытая структура.** Три латентных фактора: STEM, humanities, language +
diligence. PC1 ≈ 32.8% (STEM), PC2 ≈ 20.2% (humanities), 90% дисперсии — 8
компонент. Track: STEM 569, Humanities 523, Mixed 408; 10% меток перевёрнуты,
поэтому Mixed частично пересекается с соседями.

**Особенности.**

- 2% пропусков в `statistics`, `english`, `art`.
- 20 выбросов: у 10 все STEM-предметы = 0, у 10 = 100. Они дают высокую
  reconstruction error.
- Разные шкалы (`gpa` 0–4, `study_hours` 0–45, предметы 0–100): PCA без
  стандартизации искажает нагрузки.

**Задачи:** m1-t06, m4-t02, m4-t05.

---

## 6. `delivery_points.csv`

**2 440 точек, 5 колонок. Target нет.**
Задача: DBSCAN и сравнение с KMeans.

| Колонка | Тип | Смысл |
|---|---|---|
| `point_id` | str | ID |
| `x_km`, `y_km` | float | координаты 0–20 км |
| `avg_order_value` | float | средний чек точки |
| `delivery_time_min` | float | 8–90 мин |

**Структура.** 4 плотных гауссовых района (по 460 точек), кольцо радиуса
5.5 км вокруг (10, 10) (500 точек), 100 равномерных шумовых точек. Истинная
разметка — `datasets/_ground_truth/delivery_clusters.csv`; `-1` — шум.

**Почему DBSCAN.** KMeans(k=5) режет кольцо на дуги и склеивает районы:
ARI 0.696. DBSCAN(eps=0.6, min_samples=8) находит 5 кластеров, 5.1% шума,
ARI 0.936, silhouette без шума 0.601.

**Ловушки.**

- eps=0.5 дробит кластеры, eps=0.7+ склеивает всё в один; смотрите k-distance.
- silhouette считается только по не-шуму; сравнение с KMeans по silhouette
  некорректно, используйте ARI/визуализацию.
- Шум — не «плохие точки», а точки, не принадлежащие плотным районам.

**Задачи:** m4-t04.

---

## 7. `lifecycle_stream.csv`

**32 000 строк, 24 колонки. Target `churn` = 20.3%.**
Один сюжет на 16 недель: offline-обучение, shadow, canary, A/B, дрейф и
мониторинг.

| Колонка | Тип | Смысл / ловушка |
|---|---|---|
| `request_id` | str | ID запроса |
| `request_ts` | datetime | 16 недель с 2025-01-06 |
| `week` | int | 1–16 |
| `split` | str | `train` 1–6, `validation` 7–8, `shadow` 9–10, `canary` 11–12, `ab` 13–14, `monitor` 15–16 |
| `group` | str | `champion` / `challenger` / `none` |
| `served` | 0/1 | shadow-challenger = 0, остальные 1 |
| `traffic_pct` | int | 0 shadow, 10 canary, 50 A/B, 100 остальные |
| `tenure_months` | int | 0–72 |
| `monthly_fee` | float | корректные рубли |
| `monthly_fee_logged` | float | **в неделях 9–10 поделено на 1000**; дальше корректно |
| `support_tickets_90d` | int | 0–20; в неделях 11–13 распределение сдвинуто |
| `last_login_days_ago` | int | 0–90 |
| `num_services` | int | 1–6 |
| `contract_type` | str | month-to-month / one_year / two_year |
| `internet_service` | str | DSL / Fiber / No internet |
| `payment_method` | str | 4 способа |
| `autopay` | 0/1 | |
| `segment` | str | consumer / smb |
| `exit_survey_score` | float | **post-outcome**: только offline (недели 1–8) и только у churn=1; в online весь NaN |
| `latency_ms` | float | latency champion ~35 мс, challenger ~55 мс; canary-всплеск на неделе 12 |
| `error` | 0/1 | ошибки; canary challenger неделя 12 ~3% |
| `label_available_week` | int | `week + 2` |
| `label_available` | 0/1 | созрела ли метка к неделе 16 |
| `churn` | 0/1 | target, финально известен для всех строк |

**Сюжет по неделям.**

- 1–6: `train`.
- 7–8: `validation`.
- 9–10: `shadow`, challenger считается, но `served=0`; в `monthly_fee_logged`
  ошибка единиц.
- 11–13: `canary` 10% challenger; **data drift**: support/fee сдвинуты, AUC
  держится, калибровка в норме.
- 12: у challenger всплеск ошибок ~3%.
- 13–14: `ab` 50/50.
- 14–16: **concept drift**: признаки вернулись к baseline, но зависимость
  churn от contract/support/fee/last_login изменилась; AUC падает.
- 15–16: метки ещё не созрели.

**Ожидаемые числа.** Clean AUC на validation/shadow ≈ 0.78; leaky
`exit_survey_score` — 1.0 offline и 0.46 в shadow; A/B: champion 0.732,
challenger 0.773, bootstrap CI разницы [0.026; 0.055]; PSI support на неделе
11 ≈ 0.455; AUC на неделе 14 ≈ 0.684 при PSI ≈ 0.002.

**Задачи:** m5-t01 … m5-t06.

---

## 8. Ground truth

| Файл | Колонки | Использование |
|---|---|---|
| `_ground_truth/rfm_segments.csv` | `customer_id`, `true_segment` | проверка ARI кластеризации; не подавать в KMeans |
| `_ground_truth/delivery_clusters.csv` | `point_id`, `true_cluster` | проверка ARI DBSCAN; `-1` — шум |

Правило: truth-файлы можно использовать в `assert`/анализе качества, но не
как признак и не для выбора k в «боевом» сценарии. В задачах это явно
оговорено.

---

## 9. Известные ограничения

- Данные синтетические: зависимости заложены генератором, а не взяты из
  реального бизнеса. Они достаточны для изучения техник, но не для выводов
  о рынке.
- `churn` — не телеком-датасет из Kaggle; названия и распределения похожи,
  но значения сгенерированы.
- `credit_default` — не LendingClub; структура повторных заявок и утечка
  `client_default_rate` искусственно усилены для обучения.
- `fraud` — не реальные транзакции; сильные зависимости (device_risk) нужны,
  чтобы ROC/PR-разрыв был наглядным.
- `students_scores` — не реальные оценки; факторная структура и track
  сгенерированы.
- `delivery_points` — не реальная география; координаты условные.
- `lifecycle_stream` — синтетический 16-недельный поток; дрейф и ошибки
  усилены, чтобы этапы жизненного цикла были различимы на учебных метриках.
