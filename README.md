# Classical ML Trainer — контент-пакет и веб-портал

Набор из **30 задач по классическому ML** для тренажёра: 5 модулей, по 6 задач,
в каждом модуле по 2 задачи уровня «базовая», «средняя» и «сложная». Формат
повторяет ваши учебные порталы: **теория → условие → подсказки → решение →
критерии приёмки**, плюс датасеты и воспроизводимые reference-скрипты.

Все числа в условиях взяты из реальных прогонов на этих датасетах, а не
написаны «на глаз». Все 30 решений проверяются командой `verify.py`.

Поверх контента собран локальный портал в стиле hadoop-lab / SQL lab:
обзор, теория, задачник с фильтрами, страница задачи, решебник и данные.
Дополнительно есть **30 Jupyter-ноутбуков по задачам** — теория, данные, место
для своей попытки, подсказки и reference-решение.

## Быстрый старт

```bash
cd learning_ml
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python datasets/make_datasets.py   # пересоздать датасеты
.venv/bin/python verify.py                   # прогнать все 30 решений
.venv/bin/python export.py                   # dist/tasks.json для тренажёра

bash portal/run.sh                           # портал на http://127.0.0.1:8091
bash notebooks/run.sh                        # JupyterLab на http://127.0.0.1:8890
```

`verify.py` можно запускать по модулю:

```bash
.venv/bin/python verify.py --only m1
```

## Docker Compose

Один образ `learning-ml:local` и два сервиса:

| Сервис | Адрес | Что делает |
|---|---|---|
| `portal` | `http://127.0.0.1:8091` | FastAPI-портал, прогресс в volume `portal_data` |
| `jupyter` | `http://127.0.0.1:8890/lab` | JupyterLab, ядро `Python (learning_ml)` |

На этой машине BuildKit не видит сеть, поэтому собирать нужно legacy builder'ом:

```bash
cd /mnt/c/work/learning_ml
DOCKER_BUILDKIT=0 docker compose build
docker compose up -d
docker compose ps
```

Проверка:

```bash
curl http://127.0.0.1:8091/api/health
docker compose exec jupyter jupyter kernelspec list
```

Остановка:

```bash
docker compose down
```

`docker compose down -v` дополнительно удалит volume с прогрессом портала.

Что монтируется:

- `datasets/` — read-only;
- `notebooks/` — read-write (Jupyter сохраняет изменения);
- `solutions/` и `content/` — read-only;
- `artifacts/` — read-write;
- `portal_data` — named volume для `portal/portal.db`.

JupyterLab слушает только `127.0.0.1`, token отключён для локального учебного запуска. Docker и desktop-батники — альтернативы: не запускайте оба варианта на одних портах.

## Что внутри

```
learning_ml/
├── Dockerfile                    # Python 3.12 + ML/Jupyter, один образ
├── compose.yaml                  # portal 8091 + jupyter 8890
├── .dockerignore
├── datasets/
│   ├── make_datasets.py          # детерминированная генерация, seed 20261205
│   ├── churn.csv                 # 12 000 строк, отток 21.8%
│   ├── credit_default.csv        # 20 000 заявок, 6 592 клиента, дефолт 9.8%
│   ├── fraud.csv                 # 50 000 транзакций, fraud 0.70%
│   ├── customers_rfm.csv         # 4 000 клиентов, 5 латентных сегментов
│   ├── students_scores.csv       # 1 500 студентов, 3 трека
│   ├── delivery_points.csv       # 2 440 точек, 4 района + кольцо + шум
│   └── _ground_truth/            # истинные сегменты/кластеры — только проверка
├── content/
│   ├── modules.py                # 5 модулей + вводная теория
│   ├── m1.py … m4.py             # задачи: теория, условие, подсказки, критерии
│   └── tasks.py                  # сборка, public_tasks(), validate()
├── solutions/
│   ├── common.py                 # пути и списки признаков
│   └── m1_t01_… … m5_t06_…       # 30 самостоятельных reference-скриптов
├── notebooks/                    # 30 ноутбуков + 00_index.ipynb
│   ├── make_notebooks.py         # пересборка ноутбуков из content/
│   ├── run.sh                    # JupyterLab на 127.0.0.1:8890
│   └── README.md                 # как работать с ноутбуками
├── portal/                       # FastAPI + Jinja: UI в стиле hadoop-lab
│   ├── app.py                    # маршруты, прогресс в SQLite
│   ├── datasets.py               # карточки и предпросмотр данных
│   ├── game.py                   # сценарий Lifecycle Lab (7 шагов)
│   ├── glossary.py               # словарь терминов для подсказок
│   ├── run.sh                    # запуск uvicorn с логом в logs/portal.log
│   ├── templates/                # base, index, tasks, task, theory, solutions, datasets, jupyter, lifecycle_game, glossary
│   └── static/                   # style.css, app.js, lifecycle.js, glossary.js
├── artifacts/                    # графики и таблицы, созданные решениями
├── logs/                         # portal.log / jupyter.log (создаются при запуске)
├── dist/
│   ├── tasks.json                # публичный экспорт без решений
│   └── tasks_full.json           # экспорт с решениями
├── verify.py                     # прогон всех решений + валидация контента
├── export.py                     # JSON для встраивания в тренажёр
├── DATA_DICTIONARY.md            # колонки, пропуски, ловушки, генерация
└── requirements.txt
```

## Веб-портал

Портал повторяет структуру hadoop-lab: тёмная тема, верхнее меню, hero-блок,
карточки модулей, задачник с фильтрами, страница задачи и решебник.

```bash
bash portal/run.sh
# http://127.0.0.1:8091
```

Или напрямую:

```bash
.venv/bin/python -m uvicorn portal.app:app --host 127.0.0.1 --port 8091
```

Что есть:

- **Обзор** — прогресс по 5 модулям, карточки модулей и датасетов.
- **Теория** — вводная рамка каждого модуля и список его задач.
- **Задачник** — 30 карточек; фильтры по модулю, уровню, статусу и поиск.
  Выбранные фильтры сохраняются в `localStorage` и переживают перезагрузку.
- **Страница задачи** — теория → условие → подсказки → reference-решение →
  критерии приёмки. Код копируется одной кнопкой.
- **Решебник** — все 30 решений с раскрывающимися блоками.
- **Данные** — 7 датасетов: первые строки, типы колонок, доля пропусков, ловушки.
- **Ноутбуки** — пункт меню и кнопка на главной. Если JupyterLab запущен,
  ведёт на `00_index.ipynb`; если нет — показывает команду запуска.
- **Игра** — Lifecycle Lab: 7 решений по одному сюжету; на каждом шаге ссылка на ноутбук задачи, прогресс в localStorage.
- **Словарь** — `/glossary`, 59 терминов; в названиях задач, карточках, теории,
  условиях и подсказках термины с пунктиром показывают расшифровку, объяснение
  и «когда» при наведении или фокусе.
- **Прогресс** — SQLite `portal/portal.db`; API `/api/health` и
  `/api/tasks/{id}/solved`.

## Ноутбуки

В папке `notebooks/` лежат **30 ноутбуков — по одному на задачу** — и
`00_index.ipynb` с оглавлением. В каждом ноутбуке:

1. теория;
2. условие;
3. загрузка данных;
4. пустая ячейка «Твоя попытка»;
5. подсказки под раскрывающимися блоками;
6. reference-решение отдельной ячейкой;
7. критерии приёмки.

Запуск:

```bash
cd /mnt/c/work/learning_ml
bash notebooks/run.sh
# http://127.0.0.1:8890/lab
```

Порт `8890` выбран потому, что `8888` на этой машине уже занят другим
JupyterLab. В JupyterLab выберите ядро **Python (learning_ml)**.

С главной страницы портала: кнопка **«Jupyter-ноутбуки»** или пункт меню
**«Ноутбуки»**. Маршрут `/jupyter` сначала проверяет порт `8890`: если
JupyterLab работает — редиректит на `00_index.ipynb`, иначе показывает
инструкцию и кнопку «Проверить снова».

Прямые ссылки на конкретный ноутбук задачи есть на карточке задачи, на
странице задачи и в решебнике: `/jupyter/<task-id>` (например
`/jupyter/m5-t04`) редиректит на
`notebooks/m5_t04_canary_ab.ipynb`, если JupyterLab запущен; иначе показывает
инструкцию именно для этого файла.

С рабочего стола:

- `Classical ML Lab - Jupyter.bat` — поднимает JupyterLab и открывает браузер;
- `Classical ML Lab - Остановка.bat` — останавливает и портал, и JupyterLab.

Пересобрать ноутбуки после правок контента:

```bash
.venv/bin/python notebooks/make_notebooks.py
```

Ноутбуки генерируются из `content/m1.py … m4.py`, поэтому теория и условия
не расходятся с порталом.

### Desktop-лаунчеры

На рабочем столе лежат:

- `Classical ML Lab - Запуск.bat` — портал на `8091`
- `Classical ML Lab - Jupyter.bat` — JupyterLab на `8890`
- `Classical ML Lab - Остановка.bat` — останавливает оба сервера

Запуск портала поднимает uvicorn через WSL, ждёт `/api/health` (до 90 секунд)
и открывает `http://127.0.0.1:8091`. Запуск Jupyter ждёт `/lab` и открывает
`http://127.0.0.1:8890/lab`. Остановка делает `pkill -f '[u]vicorn portal.app:app'`
и `pkill -f '[j]upyter-lab.*learning_ml'`. Логи:
`learning_ml/logs/portal.log` и `learning_ml/logs/jupyter.log`.

Bat-файлы сделаны по местным правилам: UTF-8 без BOM, CRLF, `chcp 65001`,
`ping` вместо `timeout`, `cd /d "%~dp0"`. Кириллическое имя файла не мешает
запуску из Проводника; для теста из WSL использовалась ASCII-копия.

## Датасеты

| Файл | Строк | Target | Роль | Главные ловушки |
|---|---:|---|---|---|
| `churn.csv` | 12 000 | `churned` = 21.8% | бинарная классификация, дисбаланс, метрики, деревья, бустинги | post-outcome `cancellation_reason`, `exit_survey_score`, `account_closed_date`; high-cardinality `city`/`agent_id`; пропуски |
| `credit_default.csv` | 20 000 | `defaulted` = 9.8% | метрики, калибровка, стоимость, CV, регуляризация, SHAP, target encoding | `client_default_rate` — агрегат по target; 12 `noise_*`; повторные заявки одного клиента; временной дрейф 8.6% → 11.0% |
| `fraud.csv` | 50 000 | `fraud` = 0.70% | ROC-AUC vs PR-AUC, threshold, стоимость | сильный дисбаланс, baseline PR = 0.007; пропуски `device_risk_score` |
| `customers_rfm.csv` | 4 000 | — | KMeans, масштаб, выбор k, сегментация | разные масштабы, тяжёлый хвост `monetary_total`, 18 выбросов; истинные сегменты только в `_ground_truth` |
| `students_scores.csv` | 1 500 | `track` (3 класса) | PCA, мультикласс, PCA + классификатор | коррелированные блоки предметов, разные шкалы (`gpa` 0–4, `study_hours` 0–45), 20 выбросов, пропуски |
| `delivery_points.csv` | 2 440 | — | DBSCAN, плотность, шум | 4 плотных района + кольцо + равномерный шум; KMeans режет кольцо |
| `lifecycle_stream.csv` | 32 000 | `churn` = 20.3% | CRISP-DM, offline/online, shadow, canary, A/B, drift, monitoring | `monthly_fee_logged` в тысячах (9–10); post-outcome `exit_survey_score`; data drift 11–13 и concept drift с 14; метки с задержкой 2 недели |

Подробное описание колонок и ловушек — в `DATA_DICTIONARY.md`.

## Модули и задачи

### M1. Постановка задачи и метрики

| ID | Уровень | Задача | Данные |
|---|---|---|---|
| m1-t01 | базовая | Accuracy 78% и ноль пользы: ловушка дисбаланса | churn |
| m1-t02 | базовая | KNN без масштаба: доход съедает расстояние | credit |
| m1-t03 | средняя | ROC-AUC 0.94 против PR-AUC 0.28 | fraud |
| m1-t04 | средняя | Калибровка: дерево врёт вероятностями | credit |
| m1-t05 | сложная | Порог под деньги: FN дороже FP в 25 раз | credit |
| m1-t06 | сложная | Мультикласс: macro-F1 показывает провал Mixed | students |

### M2. Переобучение, валидация, утечки

| ID | Уровень | Задача | Данные |
|---|---|---|---|
| m2-t01 | базовая | Дерево до depth=None: train 1.0, validation 0.75 | churn |
| m2-t02 | базовая | Post-outcome утечка: AUC 0.999 — красный флаг | churn |
| m2-t03 | средняя | Агрегат по target: `client_default_rate` | credit |
| m2-t04 | средняя | KFold / GroupKFold / TimeSeriesSplit | credit |
| m2-t05 | сложная | L1 vs L2: 4, 27 и 43 признака | credit |
| m2-t06 | сложная | Nested CV: max по тесту — не качество | credit |

### M3. Ансамбли, бустинги, интерпретация

| ID | Уровень | Задача | Данные |
|---|---|---|---|
| m3-t01 | базовая | Random Forest: OOB и две важности | churn |
| m3-t02 | базовая | LightGBM: early stopping на 87 деревьях | credit |
| m3-t03 | средняя | CatBoost vs LightGBM на 200 агентах | churn |
| m3-t04 | средняя | SHAP: аддитивность, но не причинность | churn |
| m3-t05 | сложная | Тюнинг: CV +0.013, тест +0.003 | credit |
| m3-t06 | сложная | Target encoding: 0.937 на CV, 0.875 после OOF | credit |

### M4. Кластеризация и PCA

| ID | Уровень | Задача | Данные |
|---|---|---|---|
| m4-t01 | базовая | KMeans без масштаба: 64% в одном кластере | rfm |
| m4-t02 | базовая | PCA: PC1 — STEM, PC2 — humanities | students |
| m4-t03 | средняя | Выбор k: silhouette любит 4, бизнес — 5 | rfm |
| m4-t04 | средняя | DBSCAN: кольцо, которое KMeans режет | delivery |
| m4-t05 | сложная | PCA перед классификацией: +0.045 macro-F1 | students |
| m4-t06 | сложная | End-to-end RFM: 16% клиентов дают 54% выручки | rfm |

### M5. Жизненный цикл модели

| ID | Уровень | Задача | Данные |
|---|---|---|---|
| m5-t01 | базовая | CRISP-DM и acceptance gate до деплоя | lifecycle |
| m5-t02 | базовая | Offline 0.778, online 0.723: `monthly_fee` в тысячах | lifecycle |
| m5-t03 | средняя | Утечка в shadow: offline 1.0, online 0.46 | lifecycle |
| m5-t04 | средняя | Canary и A/B: challenger лучше, но canary с ошибкой 3% | lifecycle |
| m5-t05 | сложная | Data drift или concept drift: PSI высокий, AUC упал | lifecycle |
| m5-t06 | сложная | Мониторинг: 5 алертов, retrain и rollback | lifecycle |

## Формат задачи

Каждая задача — словарь:

```python
{
    "id": "m1-t01",
    "module": "m1",
    "level": "basic",              # basic / medium / hard
    "level_label": "базовая",
    "title": "...",
    "tags": ["accuracy", "recall"],
    "datasets": ["churn.csv"],
    "theory": "<p><b>Что это.</b> ...</p>",   # HTML, 5 тезисов
    "condition": "<p>...</p>",                # HTML, сценарий и шаги
    "hints": ["...", "...", "..."],            # 3 подсказки
    "acceptance": ["...", "..."],              # числовые критерии
    "solution": "...python...",                # reference-код
    "solution_file": "solutions/m1_t01_accuracy_trap.py",
}
```

Теория в каждой задаче идёт **до условия** и отвечает на пять вопросов:
что это, зачем, какая польза, когда использовать, работает ли по умолчанию.
Уровни: 2 basic + 2 medium + 2 hard в каждом модуле.

## Как встроить в тренажёр

```python
from content.tasks import MODULES, TASKS, public_tasks, TASK_BY_ID

modules = MODULES          # 5 модулей с theory/summary
tasks = public_tasks()     # без reference-решений — можно отдавать во фронтенд
task = TASK_BY_ID["m2-t03"]
```

`export.py` пишет `dist/tasks.json` и `dist/tasks_full.json` в том же формате.
Рекомендуемый порядок страницы: **заголовок → теория → условие → подсказки →
решение → критерии**. Прогресс и фильтры (уровень, модуль, статус) — на стороне
тренажёра; контент их не навязывает.

## Проверка и результаты

`verify.py` запускает все 30 скриптов в отдельных процессах и проверяет
`assert`-ы внутри них. Ожидаемый результат — `30/30 PASS`. Скрипты пишут
графики в `artifacts/` (calibration, cost curve, SHAP, PCA, кластеры).

Ключевые проверенные числа:

- churn: dummy accuracy 0.782 / recall 0; logreg AUC 0.822, recall 0.389;
  leaky AUC 0.999 против clean 0.814.
- credit: clean AUC 0.884, leaky `client_default_rate` 0.969; cost@0.5 1.75 млн,
  optimum@0.04 0.53 млн; L1 C=0.1 — 27 признаков, test 0.885.
- fraud: ROC-AUC 0.938, PR-AUC 0.276 при prevalence 0.0071.
- RFM: raw ARI 0.237 / largest 0.642; log1p+scale ARI 0.890 / largest 0.252;
  whales 15.9% клиентов / 53.7% выручки.
- PCA: PC1 32.8%, PC2 20.2%, 90% — 8 компонент; PCA(4) test macro-F1 0.761
  против 0.716.
- DBSCAN: 5 кластеров, шум 5.1%, ARI 0.936 против KMeans 0.696.
- lifecycle: clean AUC 0.778, logged fee 0.723; утечка 1.0 offline / 0.458 shadow;
  A/B 0.732 против 0.773 (CI [0.026; 0.055]); PSI 0.455 на неделе 11,
  AUC 0.684 на неделе 14.

## Зависимости

Проверено на Python 3.12: `numpy 2.5.5`, `pandas 2.3.3`, `scikit-learn 1.9.1`,
`scipy 1.18.1`, `matplotlib 3.11.2`, `lightgbm 4.7.0`, `catboost 1.2.10`,
`shap 0.54.1`, `fastapi 0.165.2`, `uvicorn 0.55.0`, `jinja2 3.1.6`,
`jupyterlab 4.6.7`, `ipykernel 6.31.0`.
В `requirements.txt` — совместимые диапазоны.

## Важно

- Датасеты **синтетические** и детерминированные (seed 20261205). Они сделаны
  так, чтобы в них были реальные учебные ловушки, а не «идеальные» данные.
- `datasets/_ground_truth/` — только для проверки кластеризации. В обучении
  эти файлы использовать нельзя.
- `client_default_rate` в credit — **учебная утечка**, не признак для модели.
- `cancellation_reason`, `exit_survey_score`, `account_closed_date` в churn —
  **post-outcome** колонки, недоступные на момент прогноза.
- Задачи не заменяют продакшен-валидацию: это учебный полигон для понимания
  метрик, утечек и техник.
