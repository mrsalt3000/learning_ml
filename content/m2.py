"""Модуль 2. Переобучение, валидация, утечки."""

from __future__ import annotations

from .base import task

TASKS_M2 = [
    task(
        task_id="m2-t01",
        module="m2",
        level="basic",
        title="Дерево до depth=None: train 1.0, validation 0.75",
        tags=["overfitting", "max_depth", "validation curve", "bias-variance"],
        datasets=["churn.csv"],
        theory="""
<p><b>Что это.</b> Переобучение — когда модель запоминает train, включая шум,
и теряет обобщение. У дерева сложность задают <code>max_depth</code>,
<code>min_samples_leaf</code>, <code>ccp_alpha</code>. Кривая train/validation
показывает, где начинается разрыв.</p>
<p><b>Зачем.</b> Дерево без ограничения глубины на churn даёт train accuracy
1.000 и validation 0.749: оно выучило каждого клиента поимённо. Чем глубже,
тем выше train и ниже validation после оптимума.</p>
<p><b>Польза.</b> Глубина 6 даёт validation 0.808 и test 0.805: модель ещё не
идеальна на train, но лучше обобщает. Кривая сложности — самый быстрый способ
увидеть bias-variance trade-off без абстрактной теории.</p>
<p><b>Когда.</b> Всегда, когда у модели есть параметр сложности: деревья,
бустинги, k в KNN, степень полинома, число компонент PCA. Смотреть на train
бессмысленно, нужен validation.</p>
<p><b>По умолчанию.</b> У <code>DecisionTreeClassifier</code> <code>max_depth=None</code>
и <code>min_samples_leaf=1</code> — дерево растёт до чистых листьев и почти
всегда переобучается на табличных данных.</p>
""",
        condition="""
<p>Загрузите <code>datasets/churn.csv</code>. Сделайте три части: 60% train,
20% validation, 20% test (стратифицированно).</p>
<ol>
<li>Для <code>max_depth</code> из [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]
обучите дерево на train и посчитайте accuracy на train и validation.</li>
<li>Постройте таблицу и график; выберите глубину по validation.</li>
<li>Переобучите выбранную глубину на train+validation и посчитайте test
accuracy.</li>
<li>Покажите строку depth=None: train и validation. Объясните разрыв.</li>
</ol>
<p>Ожидаемый порядок: depth=None train 1.000 / val 0.749; оптимум ≈ 6,
test ≈ 0.805.</p>
""",
        hints=[
            "OrdinalEncoder для категорий достаточно: дереву не нужен OneHot.",
            "Выбирайте глубину по validation, а test не используйте до финального замера.",
            "Если кривая validation плоская, смотрите не на десятые accuracy, а на разрыв train-validation.",
        ],
        acceptance=[
            "depth=None train accuracy > 0.99",
            "Лучшая глубина в диапазоне 3–10",
            "Test accuracy на выбранной глубине ≥ 0.78",
            "Сохранён график train/validation vs depth",
        ],
        solution_name="m2_t01_tree_overfit",
    ),
    task(
        task_id="m2-t02",
        module="m2",
        level="basic",
        title="Утечка post-outcome: AUC 0.999 — это красный флаг",
        tags=["leakage", "post-outcome", "availability", "AUC"],
        datasets=["churn.csv"],
        theory="""
<p><b>Что это.</b> Утечка — признак, который содержит информацию о target, но
недоступен в момент прогноза. Post-outcome утечка появляется после события:
причина оттока, оценка из exit-опроса, дата закрытия счёта.</p>
<p><b>Зачем.</b> В <code>churn.csv</code> <code>cancellation_reason</code>
заполнен у 98% ушедших и у 1.6% оставшихся, <code>exit_survey_score</code> —
у 95% ушедших. Модель учится не предсказывать отток, а определять, заполнены
ли поля после оттока.</p>
<p><b>Польза.</b> Clean-модель даёт AUC 0.814, leaky — 0.999. Разница 0.185 —
сигнал проверить доступность признаков, а не радоваться. После удаления
утечки модель снова показывает реальный, скромный уровень.</p>
<p><b>Когда.</b> Проверяйте каждый признак вопросом: «это значение существует
в момент скоринга?». Особенно колонки с пропусками, коррелирующими с target,
даты закрытия, причины, ручные комментарии, суммы после события.</p>
<p><b>По умолчанию.</b> Ни sklearn, ни бустинг не знают, что признак появился
после target. Единственная защита — data lineage и проверка доступности;
автоматической нет.</p>
""",
        condition="""
<p>Загрузите <code>datasets/churn.csv</code>, цель — <code>churned</code>.
Сделайте два набора признаков:</p>
<ul>
<li><b>clean</b>: <code>CHURN_NUM + CHURN_CAT</code>;</li>
<li><b>leaky</b>: те же плюс <code>cancellation_reason</code>,
<code>exit_survey_score</code>, <code>account_closed_date</code>.</li>
</ul>
<ol>
<li>Для каждого набора обучите <code>HistGradientBoostingClassifier</code>
и посчитайте ROC-AUC на одном и том же test split.</li>
<li>Выведите долю пропусков в leaky-колонках отдельно для <code>churned=0</code>
и <code>churned=1</code>.</li>
<li>Объясните, какой механизм использует модель и почему это не прогноз.</li>
<li>Предложите, какие признаки можно оставить и как их переделать в
доступные на момент скоринга.</li>
</ol>
<p>Ожидаемый порядок: clean AUC ≈ 0.814, leaky ≈ 0.999, прирост ≈ +0.185.</p>
""",
        hints=[
            "Сравните `isna().mean()` по target: у clean-признаков такой связи нет.",
            "OneHot для leaky-колонок с min_frequency=5 достаточно, чтобы увидеть эффект.",
            "Не пытайтесь «улучшить» leaky-модель: задача — обнаружить и убрать утечку.",
        ],
        acceptance=[
            "Clean AUC &lt; 0.88, leaky AUC > 0.97",
            "Разрыв ≥ 0.10",
            "Показана связь пропусков leaky-колонок с target",
            "В выводе сформулировано правило доступности признака",
        ],
        solution_name="m2_t02_target_leakage",
    ),
    task(
        task_id="m2-t03",
        module="m2",
        level="medium",
        title="Агрегат по target: client_default_rate выглядит гениально",
        tags=["leakage", "target encoding", "aggregate", "entity"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Агрегированная утечка — признак, посчитанный как среднее
target по группе (клиенту, магазину, врачу), включая текущую строку. Для
клиента с одной заявкой такой признак буквально равен target.</p>
<p><b>Зачем.</b> В <code>credit_default.csv</code> <code>client_default_rate</code>
— средний <code>defaulted</code> по всем заявкам клиента. Он коррелирует с
target на 0.71 и поднимает AUC с 0.884 до 0.969. Выглядит как сильный
предиктор, но в момент решения будущий дефолт ещё неизвестен.</p>
<p><b>Польза.</b> Вы научитесь отличать «сильный признак» от «признака,
который знает ответ». Правильная замена — историческая частота дефолтов
строго до даты заявки, посчитанная по прошлым заявкам, или OOF target
encoding.</p>
<p><b>Когда.</b> Любые groupby-агрегаты target: средний чек по клиенту,
доля возвратов по магазину, конверсия по менеджеру. Если в агрегат попала
текущая строка или будущие события — это утечка.</p>
<p><b>По умолчанию.</b> Pandas <code>groupby().transform("mean")</code>
включает текущую строку; никакого предупреждения не будет. Нужно явно
исключать текущую target и сдвигать окно по времени.</p>
""",
        condition="""
<p>Загрузите <code>datasets/credit_default.csv</code>, цель — <code>defaulted</code>.
Сравните две модели логистической регрессии на одном split 75/25:</p>
<ol>
<li><b>clean</b>: <code>CREDIT_NUM + CREDIT_CAT</code>;</li>
<li><b>leaky</b>: те же плюс <code>client_default_rate</code>.</li>
</ol>
<p>Посчитайте ROC-AUC и PR-AUC, корреляцию <code>client_default_rate</code>
с target и число уникальных значений. Объясните, почему признак нельзя
использовать при скоринге и как построить его корректную версию (as-of
по дате, только прошлые заявки, OOF).</p>
<p>Ожидаемый порядок: clean AUC ≈ 0.884, leaky ≈ 0.969; корреляция ≈ 0.71.</p>
""",
        hints=[
            "Посмотрите, сколько у клиента заявок: при одной заявке `client_default_rate` равен target.",
            "Сравните не только AUC, но и количество уникальных значений: 24 значения на 20k строк — это агрегат.",
            "Корректная версия должна использовать только `application_date` &lt; текущей и не включать текущую строку.",
        ],
        acceptance=[
            "Clean AUC &lt; 0.90, leaky AUC > 0.95",
            "Разрыв ≥ 0.05, корреляция признака с target ≥ 0.5",
            "В выводе описан корректный as-of/OOF вариант",
        ],
        solution_name="m2_t03_aggregate_leakage",
    ),
    task(
        task_id="m2-t04",
        module="m2",
        level="medium",
        title="KFold, GroupKFold, TimeSeriesSplit: одинаковый AUC, разный вопрос",
        tags=["cross-validation", "GroupKFold", "TimeSeriesSplit", "groups"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Кросс-валидация делит данные на фолды и усредняет score.
KFold — случайные строки, StratifiedKFold — сохраняет долю классов,
GroupKFold — не разрывает группы (клиента), TimeSeriesSplit — обучает на
прошлом и валидирует на будущем.</p>
<p><b>Зачем.</b> В credit у клиента несколько заявок. Случайный KFold кладёт
заявки одного клиента в train и validation, и модель проверяется на тех же
клиентах. TimeSeriesSplit проверяет будущие заявки, где есть временной дрейф.</p>
<p><b>Польза.</b> Средний AUC почти одинаков (0.877–0.882), но смысл разный.
GroupKFold отвечает «как модель работает на новых клиентах», TimeSeriesSplit
— «как на будущем». Для скоринга нужен group+time, даже если score ниже.</p>
<p><b>Когда.</b> Группы — клиенты, пациенты, магазины, устройства. Время —
если есть дата и продакшен предсказывает будущее. Stratified — базовый
дефолт для классификации без групп и времени.</p>
<p><b>По умолчанию.</b> <code>cross_val_score</code> с целым числом использует
KFold (для классификатора — StratifiedKFold), но не знает ни про группы,
ни про время. Их нужно передать явно.</p>
""",
        condition="""
<p>Загрузите <code>datasets/credit_default.csv</code>, отсортируйте по
<code>application_date</code>, цель — <code>defaulted</code>, группа —
<code>client_id</code>.</p>
<ol>
<li>Обучите один и тот же Pipeline (медиана + StandardScaler + OneHot +
LogisticRegression) с четырьмя схемами: KFold(5), StratifiedKFold(5),
GroupKFold(5), TimeSeriesSplit(5).</li>
<li>Выведите score по фолдам, mean и std для каждой схемы.</li>
<li>Объясните, на какой вопрос отвечает каждая схема и какую выбрать для
кредитного скоринга.</li>
<li>Проверьте, что GroupKFold получает <code>groups=client_id</code>, а
TimeSeriesSplit — данные, отсортированные по дате.</li>
</ol>
<p>Ожидаемый порядок: KFold ≈ 0.881, Stratified ≈ 0.881, Group ≈ 0.882,
TimeSeries ≈ 0.877; std 0.004–0.010.</p>
""",
        hints=[
            "`cross_val_score(..., groups=...)` работает только для GroupKFold; для остальных groups не передавайте.",
            "TimeSeriesSplit не перемешивает данные: сначала отсортируйте по дате.",
            "Если mean почти одинаков, смотрите на std и на смысл фолдов, а не на третью цифру.",
        ],
        acceptance=[
            "Все четыре схемы посчитаны на одном Pipeline",
            "GroupKFold использует client_id, TimeSeriesSplit — сортировку по дате",
            "TimeSeriesSplit mean ниже Stratified, GroupKFold отличается от Stratified &lt; 0.02",
            "В выводе объяснено, какую схему выбрать для продакшена",
        ],
        solution_name="m2_t04_cv_strategies",
    ),
    task(
        task_id="m2-t05",
        module="m2",
        level="hard",
        title="L1 vs L2: 4 признака, 27 признаков и все 43",
        tags=["regularization", "L1", "L2", "sparsity", "coefficient path"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> L2-регуляризация штрафует сумму квадратов коэффициентов и
распределяет вес по коррелированным признакам. L1 штрафует сумму модулей и
зануляет часть коэффициентов, выполняя отбор признаков.</p>
<p><b>Зачем.</b> В credit 43 признака после OneHot, среди них коррелированные
доходы, регионы и 12 шумовых колонок. Без регуляризации логистическая
регрессия может переобучиться; слишком сильная L1 оставит 4 признака и
потеряет AUC.</p>
<p><b>Польза.</b> L1 при C=0.003 оставляет 4 признака (AUC 0.872), при C=0.1 —
27 признаков и test AUC 0.885, как у L2 со всеми 43. Вы видите путь
коэффициентов и цену разреженности.</p>
<p><b>Когда.</b> L2 — дефолт, когда признаки коррелированы и нужна
стабильность. L1 — когда нужна интерпретируемая модель с малым числом
признаков. ElasticNet — компромисс.</p>
<p><b>По умолчанию.</b> <code>LogisticRegression</code> использует L2 с
<code>C=1.0</code>. <code>C</code> — обратная сила регуляризации: меньше C —
сильнее штраф. Optimal C ищется по CV, не по тесту.</p>
""",
        condition="""
<p>Загрузите <code>datasets/credit_default.csv</code>, цель — <code>defaulted</code>.
Используйте <code>CREDIT_NUM + CREDIT_CAT</code> (43 признака после OneHot).</p>
<ol>
<li>Для <code>penalty="l1"</code> и <code>"l2"</code>, <code>C</code> из
[0.003, 0.01, 0.03, 0.1, 0.3, 1, 3] обучите Pipeline (медиана + scale +
OneHot + LogisticRegression, solver="liblinear").</li>
<li>Для каждого C выведите число ненулевых коэффициентов, L1-норму, CV AUC
(4 фолда) и test AUC.</li>
<li>Выберите лучший C по CV для L1 и L2; сравните test.</li>
<li>Покажите, какие признаки L1 обнулил при лучшем C.</li>
<li>Постройте путь L1-нормы коэффициентов от C.</li>
</ol>
<p>Ожидаемый порядок: L1 C=0.003 — 4 признака, test ≈ 0.872; L1 C=0.1 —
27 признаков, test ≈ 0.885; L2 — 43 признака, test ≈ 0.884.</p>
""",
        hints=[
            "Масштабируйте признаки до регуляризации: иначе штраф зависит от единиц измерения.",
            "`np.abs(coef) > 1e-8` — практический критерий ненулевого коэффициента.",
            "Сравнивайте CV и test: сильная L1 может улучшить интерпретируемость, но потерять AUC.",
        ],
        acceptance=[
            "L1 при C=0.003 оставляет ≤ 10 признаков",
            "L2 оставляет все 43 признака",
            "Лучший L1 по CV имеет 10–38 ненулевых и test в пределах 0.01 от L2",
            "Сохранён путь коэффициентов, вывод объясняет разницу L1/L2",
        ],
        solution_name="m2_t05_regularization",
    ),
    task(
        task_id="m2-t06",
        module="m2",
        level="hard",
        title="Nested CV: почему max по тесту — не качество модели",
        tags=["nested CV", "model selection", "holdout", "optimism"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Nested CV — внешний CV для оценки процедуры «выбрать
гиперпараметры по внутреннему CV и обучить». Внутренний CV выбирает модель,
внешний измеряет, как этот выбор обобщает на новых данных.</p>
<p><b>Зачем.</b> Если перебирать гиперпараметры по тесту и взять максимум, тест
перестаёт быть независимым. На выборке 5 000 строк max по тесту 0.843, а
честная оценка процедуры — 0.814: разница 0.029 — это подгонка под конкретные
1 000 строк.</p>
<p><b>Польза.</b> Nested CV даёт оценку, которую можно сравнивать между
моделями и командами: она включает неопределённость выбора. Тест остаётся
для одного финального числа, а не для перебора.</p>
<p><b>Когда.</b> Когда гиперпараметры или модель выбираются на данных и нужно
честно оценить весь пайплайн; особенно на малых и средних выборках, где
разброс фолдов большой.</p>
<p><b>По умолчанию.</b> <code>GridSearchCV.best_score_</code> — это внутренний
CV, а не оценка обобщения. <code>best_estimator_.score(X_test)</code> —
одна точка, подверженная случайности split'а.</p>
""",
        condition="""
<p>Возьмите случайные 5 000 строк <code>credit_default.csv</code>
(<code>np.random.default_rng(7)</code>). Цель — <code>defaulted</code>,
модель — дерево с сеткой <code>max_depth</code> × <code>min_samples_leaf</code>.</p>
<ol>
<li>Разделите 80/20 на train/test.</li>
<li>На train запустите <code>GridSearchCV</code> с 5-фолдовым
<code>StratifiedKFold</code>; запишите <code>best_score_</code>, лучшие
параметры и test AUC лучшей модели.</li>
<li>Для каждого кандидата обучите модель на train и оцените на test; возьмите
максимум. Сравните с честным test.</li>
<li>Посчитайте nested CV: <code>cross_val_score(GridSearchCV(...), X, y, cv=5)</code>.</li>
<li>Объясните, какая из четырёх цифр что измеряет.</li>
</ol>
<p>Ожидаемый порядок: best CV ≈ 0.824, test лучшей ≈ 0.820, max по test ≈
0.843, nested ≈ 0.814 ± 0.028.</p>
""",
        hints=[
            "`best_score_` — среднее по внутренним фолдам; оно не знает, что вы потом смотрите на test.",
            "Для «неправильного» max по тесту переберите `search.cv_results_['params']` и обучите каждого кандидата.",
            "Nested CV — это `GridSearchCV` внутри `cross_val_score`; внешние фолды не должны пересекаться с внутренними.",
        ],
        acceptance=[
            "max по test превышает честный test минимум на 0.02",
            "Nested CV отличается от best CV не более чем на 0.02",
            "Best CV − test &lt; 0.01",
            "В выводе объяснено, что оценивает каждая цифра",
        ],
        solution_name="m2_t06_nested_cv",
    ),
]
