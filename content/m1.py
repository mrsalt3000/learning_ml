"""Модуль 1. Постановка задачи и метрики."""

from __future__ import annotations

from .base import task

TASKS_M1 = [
    task(
        task_id="m1-t01",
        module="m1",
        level="basic",
        title="Accuracy 78% и ноль пользы: ловушка дисбаланса",
        tags=["accuracy", "confusion matrix", "precision/recall", "дисбаланс"],
        datasets=["churn.csv"],
        theory="""
<p><b>Что это.</b> Accuracy — доля правильных ответов. Матрица ошибок раскладывает
их на TP (верно нашли отток), FP (ложная тревога), FN (пропустили отток) и TN
(верно оставили в покое). Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 —
их гармоническое среднее.</p>
<p><b>Зачем.</b> В <code>churn.csv</code> отток 21.8%. Модель «все останутся»
даёт accuracy 78.2%, recall 0 и ни одного клиента для удержания. Accuracy
здесь измеряет долю большинства, а не качество.</p>
<p><b>Польза.</b> Recall отвечает на вопрос «сколько реальных отточников мы
поймали», precision — «сколько из позванных действительно уйдут», PR-AUC
суммирует качество по всем порогам. Для кампании удержания обычно важен recall
при приемлемом precision и бюджете звонков.</p>
<p><b>Когда.</b> При любом дисбалансе и разной стоимости ошибок: отток, fraud,
дефолт, болезнь. Accuracy можно показывать только рядом с балансом классов и
матрицей ошибок.</p>
<p><b>По умолчанию.</b> <code>predict()</code> режет вероятность по 0.5, а
<code>accuracy_score</code> ничего не знает о цене ошибок. Это удобные
дефолты для сбалансированных задач и плохие — для оттока.</p>
""",
        condition="""
<p>Загрузите <code>datasets/churn.csv</code>. Целевой признак — <code>churned</code>.
Сделайте стратифицированный split 75/25.</p>
<ol>
<li>Обучите <code>DummyClassifier(strategy="most_frequent")</code> и
<code>LogisticRegression</code> на признаках <code>CHURN_NUM + CHURN_CAT</code>
(пропуски — медиана/мода, категории — OneHot).</li>
<li>Выведите таблицу: accuracy, precision, recall, F1, ROC-AUC, PR-AUC для
обеих моделей.</li>
<li>Покажите матрицу ошибок logreg и объясните, почему accuracy dummy высокая,
а recall нулевой.</li>
<li>Сформулируйте, какую метрику вы бы взяли для кампании удержания и почему
одной accuracy недостаточно.</li>
</ol>
<p>Ожидаемый порядок: dummy accuracy ≈ 0.78, recall = 0; logreg accuracy ≈ 0.81,
recall ≈ 0.39, ROC-AUC ≈ 0.82.</p>
""",
        hints=[
            "Сначала посмотрите на долю класса: `y.mean()`. Если она 0.22, «все 0» уже даёт 0.78 accuracy.",
            "Для dummy посчитайте не только accuracy, но и recall: `recall_score(y_test, pred)`. Он будет 0.",
            "Сравнивайте модели по recall/F1/PR-AUC, а accuracy оставьте как диагностику баланса.",
        ],
        acceptance=[
            "Dummy accuracy ≥ 0.75, dummy recall = 0",
            "Logreg recall ≥ 0.35, ROC-AUC ≥ 0.80",
            "В выводе объяснено, почему accuracy не подходит для оттока",
        ],
        solution_name="m1_t01_accuracy_trap",
    ),
    task(
        task_id="m1-t02",
        module="m1",
        level="basic",
        title="KNN без масштаба: доход съедает расстояние",
        tags=["масштабирование", "StandardScaler", "MinMaxScaler", "KNN"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Масштабирование приводит признаки к сопоставимому диапазону:
StandardScaler делает среднее 0 и std 1, MinMaxScaler — диапазон [0, 1],
RobustScaler использует медиану и IQR.</p>
<p><b>Зачем.</b> KNN, KMeans, SVM и регуляризованная логистическая регрессия
считают расстояние или штраф по сумме признаков. Если <code>income</code>
измеряется сотнями тысяч, а <code>debt_to_income</code> — долями, доход
доминирует, и остальные признаки почти не влияют.</p>
<p><b>Польза.</b> После масштабирования KNN видит сигнал по всем признакам:
AUC растёт с 0.51 до 0.83, F1 — с 0 до 0.31. Модель начинает различать
заёмщиков, а не искать соседей по размеру дохода.</p>
<p><b>Когда.</b> Всегда для distance-based и linear-моделей с регуляризацией.
Деревья и бустинги инвариантны к монотонным преобразованиям, им масштаб не
нужен (но пропуски и категории всё равно надо обрабатывать).</p>
<p><b>По умолчанию.</b> Sklearn не масштабирует автоматически. Scaler нужно
вставить в <code>Pipeline</code> и fit'ить только на train, иначе статистики
test попадут в обучение.</p>
""",
        condition="""
<p>Возьмите <code>datasets/credit_default.csv</code>. Для скорости случайно
отберите 6 000 строк (seed 0) и используйте 15 числовых признаков без
<code>noise_*</code> и без <code>client_default_rate</code>.</p>
<ol>
<li>Разделите 75/25 стратифицированно по <code>defaulted</code>.</li>
<li>Обучите три KNN (<code>n_neighbors=15, weights="distance"</code>):
без масштаба, со <code>StandardScaler</code>, с <code>MinMaxScaler</code>.
Пропуски заполняйте медианой до scaler'а.</li>
<li>Выведите ROC-AUC и F1 при пороге 0.5 для каждого варианта.</li>
<li>Покажите std/range нескольких признаков и объясните, какой из них
доминирует в евклидовом расстоянии.</li>
</ol>
<p>Ожидаемый результат: без масштаба AUC ≈ 0.51 и F1 = 0; StandardScaler —
AUC ≈ 0.83, F1 ≈ 0.31.</p>
""",
        hints=[
            "Посмотрите на `X.std()`: у income std в десятки тысяч, у debt_to_income — десятые.",
            "Соберите Pipeline: imputer → scaler → KNN. Для сравнения просто уберите scaler.",
            "Если raw-модель предсказывает только 0, F1 = 0 — это тоже результат, а не ошибка кода.",
        ],
        acceptance=[
            "Raw KNN ROC-AUC ≤ 0.60, F1 ≤ 0.05",
            "StandardScaler и MinMaxScaler дают ROC-AUC ≥ 0.75",
            "Прирост AUC от масштабирования ≥ 0.20, вывод объясняет причину",
        ],
        solution_name="m1_t02_scaling_knn",
    ),
    task(
        task_id="m1-t03",
        module="m1",
        level="medium",
        title="ROC-AUC 0.94 против PR-AUC 0.28: честная метрика для fraud",
        tags=["ROC-AUC", "PR-AUC", "дисбаланс", "threshold", "cost"],
        datasets=["fraud.csv"],
        theory="""
<p><b>Что это.</b> ROC-AUC измеряет вероятность, что случайный положительный
объект получит больший score, чем случайный отрицательный. PR-AUC (average
precision) усредняет precision при изменении recall и чувствителен к доле
положительного класса.</p>
<p><b>Зачем.</b> В <code>fraud.csv</code> мошенничество — 0.7%. ROC-AUC может
быть 0.94, потому что отрицательных объектов огромное множество и модель
хорошо их ранжирует. Но при 0.5% ложных срабатываний precision падает, и
ручной разбор захлёбывается.</p>
<p><b>Польза.</b> PR-AUC показывает качество именно на редком классе: baseline
равен prevalence (0.007), модель с PR-AUC 0.28 даёт lift в 39 раз. Вместе с
кривой precision-recall можно выбрать порог под стоимость FN/FP.</p>
<p><b>Когда.</b> Когда положительный класс редкий и важен (fraud, аварии,
редкие болезни). ROC-AUC оставляйте для сравнения моделей и сбалансированных
задач, но не как единственную метрику.</p>
<p><b>По умолчанию.</b> Многие библиотеки и дашборды показывают ROC-AUC по
умолчанию; threshold 0.5 — тоже дефолт, который на дисбалансе почти всегда
не оптимален.</p>
""",
        condition="""
<p>Загрузите <code>datasets/fraud.csv</code>, цель — <code>fraud</code>.
Сделайте стратифицированный split 70/30.</p>
<ol>
<li>Обучите логистическую регрессию на <code>FRAUD_NUM + FRAUD_CAT</code>
(медиана/мода + OneHot).</li>
<li>Посчитайте prevalence, ROC-AUC, PR-AUC. Сравните PR-AUC с baseline
<code>y_test.mean()</code>.</li>
<li>При пороге 0.5 выведите precision, recall, FP, FN.</li>
<li>Найдите порог, максимизирующий F1, и порог, минимизирующий стоимость
<code>FN*5000 + FP*50</code>. Сравните с порогом 0.5.</li>
<li>Объясните, почему ROC-AUC 0.94 не означает «модель готова к продакшену».</li>
</ol>
<p>Ожидаемый порядок: prevalence ≈ 0.007, ROC-AUC ≈ 0.94, PR-AUC ≈ 0.28,
лучший F1 ≈ 0.39 при пороге ≈ 0.16; при 0.5 precision ≈ 0.64, recall ≈ 0.09.</p>
""",
        hints=[
            "Сравнивайте PR-AUC не с 0.5, а с prevalence: baseline для случайного ранжирования.",
            "Для порога по стоимости постройте сетку threshold и для каждого посчитайте confusion matrix.",
            "Порог 0.5 может давать высокий precision и почти нулевой recall — это не ошибка, это выбор точки на кривой.",
        ],
        acceptance=[
            "ROC-AUC ≥ 0.90, PR-AUC в диапазоне 0.20–0.35",
            "PR-AUC ≥ 20 × prevalence",
            "Порог минимума стоимости &lt; 0.30, стоимость &lt; 60% от стоимости при 0.5",
            "В выводе объяснена разница ROC-AUC и PR-AUC",
        ],
        solution_name="m1_t03_roc_pr_fraud",
    ),
    task(
        task_id="m1-t04",
        module="m1",
        level="medium",
        title="Калибровка: дерево ранжирует неплохо, но вероятности врёт",
        tags=["calibration", "Brier score", "reliability diagram", "isotonic"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Калибровка — согласованность предсказанной вероятности с
наблюдаемой частотой. Если модель говорит 0.2 для группы клиентов, примерно
20% из них должны оказаться дефолтными. Brier score = средний квадрат
разности вероятности и 0/1; reliability diagram показывает расхождение по
бинам.</p>
<p><b>Зачем.</b> Дерево с глубокими листьями часто выдаёт 0 или 1: оно
уверено даже там, где данных мало. AUC при этом может быть нормальным, но
ожидаемую стоимость по вероятностям считать нельзя.</p>
<p><b>Польза.</b> Sigmoid/isotonic калибровка подгоняет шкалу, не меняя
порядок объектов: Brier падает с 0.079 до 0.070, а вероятности становятся
пригодными для риск-политик и расчёта ожидаемых потерь.</p>
<p><b>Когда.</b> Когда вероятность используется как число: ожидаемая стоимость,
резервирование, тариф, приоритизация звонков. Если нужно только ранжирование
(top-K), калибровка менее важна.</p>
<p><b>По умолчанию.</b> Logistic regression обычно калибрована лучше деревьев,
но это не гарантия. <code>CalibratedClassifierCV</code> по умолчанию делает
sigmoid-калибровку с CV; isotonic гибче, но требует больше данных.</p>
""",
        condition="""
<p>Возьмите <code>datasets/credit_default.csv</code>, цель — <code>defaulted</code>.
Разделите 75/25 стратифицированно.</p>
<ol>
<li>Обучите <code>DecisionTreeClassifier(max_depth=8)</code> и две версии
<code>CalibratedClassifierCV</code>: <code>method="sigmoid"</code> и
<code>method="isotonic"</code>, <code>cv=5</code>.</li>
<li>Посчитайте Brier score, ROC-AUC и среднюю предсказанную вероятность для
трёх вариантов.</li>
<li>Постройте reliability diagram (calibration_curve, 10 бинов) и сохраните
график.</li>
<li>Объясните, почему AUC может вырасти после калибровки и почему Brier —
более прямая метрика качества вероятностей.</li>
</ol>
<p>Ожидаемый порядок: Brier 0.079 → 0.072 (sigmoid) → 0.070 (isotonic),
AUC 0.81 → 0.85; средняя вероятность ≈ 0.10 при доле дефолта 0.098.</p>
""",
        hints=[
            "Дерево без калибровки часто выдаёт вероятности ровно 0 или 1 — посмотрите их распределение.",
            "CalibratedClassifierCV обучайте внутри Pipeline, чтобы preprocessing не утекал.",
            "Brier — это среднее (p - y)^2; он одновременно наказывает за плохое ранжирование и за плохую шкалу.",
        ],
        acceptance=[
            "Brier: raw > sigmoid > isotonic",
            "ROC-AUC калиброванной модели ≥ raw",
            "Средняя предсказанная вероятность отличается от prevalence не более чем на 0.02",
            "Сохранён reliability diagram",
        ],
        solution_name="m1_t04_calibration",
    ),
    task(
        task_id="m1-t05",
        module="m1",
        level="hard",
        title="Порог под деньги: FN дороже FP в 25 раз",
        tags=["cost-sensitive", "threshold", "confusion matrix", "capacity"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Ожидаемая стоимость решения = FN × C(FN) + FP × C(FP).
Порог — не свойство модели, а решение бизнеса: он выбирает точку на
precision-recall кривой.</p>
<p><b>Зачем.</b> Пропущенный дефолт стоит 5 000, лишняя проверка — 200.
Порог 0.5 минимизирует ошибки «в среднем», но не деньги: он оставляет 347
пропущенных дефолтов и экономит на 78 ложных тревогах.</p>
<p><b>Польза.</b> Сдвиг порога до ≈0.04 снижает ожидаемую стоимость с 1.75 млн
до 0.53 млн (−69%), хотя accuracy и «аккуратность» падают. Появляется язык,
на котором модель можно согласовать с бизнесом.</p>
<p><b>Когда.</b> Когда известна матрица стоимости и/или ёмкость команды
(например, можно позвонить только 500 клиентам). Тогда решается задача
top-K или threshold с ограничением.</p>
<p><b>По умолчанию.</b> Sklearn возвращает вероятности; порог 0.5 — дефолт
<code>predict</code>, не имеющий отношения к экономике. Порог нужно выбирать
на validation, а тест использовать один раз.</p>
""",
        condition="""
<p>Загрузите <code>datasets/credit_default.csv</code>, цель — <code>defaulted</code>.
Обучите логистическую регрессию на 75% train, оценивайте на 25% test.</p>
<ol>
<li>Постройте сетку порогов 0.01…0.90 и для каждого посчитайте
<code>cost = FN*5000 + FP*200</code>.</li>
<li>Найдите оптимальный порог и стоимость; сравните с порогом 0.5 и посчитайте
экономию в процентах.</li>
<li>Отдельно посчитайте стоимость правила «проверить 500 клиентов с наибольшей
вероятностью».</li>
<li>Постройте график cost vs threshold с линиями оптимума и 0.5.</li>
<li>Объясните, почему optimum уходит влево и что произойдёт, если FP подорожает
до 2 000.</li>
</ol>
<p>Ожидаемый порядок: AUC ≈ 0.884; cost@0.5 ≈ 1.75 млн; optimum ≈ 0.04,
cost ≈ 0.53 млн (−69%); top-500 ≈ 1.23 млн.</p>
""",
        hints=[
            "Стоимость считается по матрице ошибок, а не по accuracy: `tn, fp, fn, tp = confusion_matrix(...).ravel()`.",
            "Оптимум — это `argmin(costs)`, а не точка, где precision = recall.",
            "Top-K — это порог, который зависит от строки: возьмите `np.argsort(-proba)[:500]`.",
        ],
        acceptance=[
            "ROC-AUC ≥ 0.85",
            "Оптимальный порог &lt; 0.10, экономия ≥ 50% относительно 0.5",
            "Стоимость top-500 > стоимости оптимального порога",
            "Сохранён график cost curve, вывод связывает порог с C(FN)/C(FP)",
        ],
        solution_name="m1_t05_cost_threshold",
    ),
    task(
        task_id="m1-t06",
        module="m1",
        level="hard",
        title="Мультикласс: macro-F1 показывает провал, weighted — прячет",
        tags=["multiclass", "macro/micro/weighted", "class_weight", "confusion"],
        datasets=["students_scores.csv"],
        theory="""
<p><b>Что это.</b> В мультиклассе precision/recall/F1 считаются по каждому
классу, а затем усредняются: macro — простым средним (все классы равны),
weighted — по числу объектов класса, micro — по сумме TP/FP/FN (для
одноклассового прогноза совпадает с accuracy).</p>
<p><b>Зачем.</b> В <code>students_scores.csv</code> три трека: STEM,
Humanities, Mixed. Mixed — самый трудный и пересекается с соседями. Accuracy
0.747 и weighted-F1 0.735 выглядят нормально, но Mixed-F1 = 0.52: треть
«смешанных» студентов теряется.</p>
<p><b>Польза.</b> Macro-F1 сразу показывает слабый класс, а confusion matrix —
куда именно он уходит. <code>class_weight="balanced"</code> поднимает Mixed-F1
до 0.65 и macro-F1 до 0.78, хотя accuracy растёт всего до 0.787.</p>
<p><b>Когда.</b> Когда классы не равны по важности или по размеру, и ошибка
на редком классе так же дорога, как на частом. Если важен только общий объём
правильных ответов — weighted/accuracy, но это нужно явно проговорить.</p>
<p><b>По умолчанию.</b> <code>f1_score</code> по умолчанию использует binary;
для мультикласса нужно явно указать <code>average="macro"</code> или
<code>"weighted"</code>. <code>class_weight</code> по умолчанию None.</p>
""",
        condition="""
<p>Загрузите <code>datasets/students_scores.csv</code>, цель — <code>track</code>,
признаки — <code>STUDENT_FEATURES</code>. Split 75/25 стратифицированно.</p>
<ol>
<li>Обучите логистическую регрессию (медиана + StandardScaler).</li>
<li>Выведите accuracy, macro-F1, weighted-F1 и F1 по каждому классу.</li>
<li>Покажите confusion matrix: куда чаще всего уходит Mixed.</li>
<li>Повторите с <code>class_weight="balanced"</code> и сравните macro-F1 и
F1 Mixed.</li>
<li>Объясните, почему accuracy и weighted-F1 завышают качество на Mixed.</li>
</ol>
<p>Ожидаемый порядок: base accuracy 0.747, macro-F1 0.716, weighted 0.735,
Mixed-F1 0.517; balanced: 0.787 / 0.776 / 0.787 / Mixed 0.654.</p>
""",
        hints=[
            "`f1_score(..., average=None, labels=[...])` даёт F1 по классам; не забудьте про zero_division.",
            "Confusion matrix удобно вывести как DataFrame с названиями классов.",
            "Сравнивайте balanced и base по macro-F1, а не только по accuracy.",
        ],
        acceptance=[
            "Mixed-F1 без балансировки &lt; 0.60",
            "Macro-F1 с class_weight выше, чем без",
            "Mixed-F1 с class_weight > 0.60",
            "В выводе объяснена разница macro и weighted",
        ],
        solution_name="m1_t06_multiclass",
    ),
]
