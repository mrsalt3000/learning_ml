"""Модуль 3. Ансамбли, бустинги, интерпретация."""

from __future__ import annotations

from .base import task

TASKS_M3 = [
    task(
        task_id="m3-t01",
        module="m3",
        level="basic",
        title="Random Forest: OOB и две разные важности признаков",
        tags=["RandomForest", "bagging", "OOB", "permutation importance"],
        datasets=["churn.csv"],
        theory="""
<p><b>Что это.</b> Random Forest — много деревьев на bootstrap-подвыборках и
случайных подмножествах признаков; ответ усредняется. Bagging снижает
variance, OOB (out-of-bag) — бесплатная валидация на объектах, не попавших
в bootstrap конкретного дерева.</p>
<p><b>Зачем.</b> Одиночное дерево depth=6 на churn даёт AUC 0.784; лес из 300
деревьев — 0.822 без настройки. OOB accuracy 0.817 почти совпадает с test
0.811, поэтому OOB можно использовать для грубой оценки без отдельного
holdout.</p>
<p><b>Польза.</b> Лес устойчивее к шуму и выбросам, а две важности отвечают
на разные вопросы: impurity — «сколько примеси убрал признак при разбиениях»,
permutation — «насколько упадёт качество, если перемешать признак».</p>
<p><b>Когда.</b> Табличные данные, нужен сильный baseline без долгой настройки;
много категорий и нелинейности; важна устойчивость. Для максимального
качества на табличке обычно проверяют ещё бустинг.</p>
<p><b>По умолчанию.</b> <code>n_estimators=100</code>, <code>max_features="sqrt"</code>,
<code>oob_score=False</code>. OOB нужно включить явно, и он честен только
для bootstrap-выборок.</p>
""",
        condition="""
<p>Загрузите <code>datasets/churn.csv</code>. Категории закодируйте
OrdinalEncoder, числовые — медианой. Split 75/25 стратифицированно.</p>
<ol>
<li>Обучите одиночное дерево <code>max_depth=6</code> и RandomForest
(<code>n_estimators=300, min_samples_leaf=5, max_features="sqrt",
oob_score=True</code>).</li>
<li>Сравните ROC-AUC и accuracy; выведите OOB accuracy.</li>
<li>Посчитайте impurity importance и permutation importance
(<code>n_repeats=5, scoring="roc_auc"</code>). Выведите top-8 каждую.</li>
<li>Сравните важность <code>city</code> и <code>agent_id</code> в двух
подходах и объясните расхождение.</li>
</ol>
<p>Ожидаемый порядок: tree AUC 0.784, RF 0.822, OOB 0.817;
city impurity 0.056 / permutation 0.001; agent 0.069 / 0.000.</p>
""",
        hints=[
            "Permutation importance считается на test или validation, а не на train.",
            "Impurity importance для высокой кардинальности завышена: у признака много способов разрезать выборку.",
            "Если permutation importance отрицательная, признак шумит; это нормально для случайных колонок.",
        ],
        acceptance=[
            "RF ROC-AUC выше tree минимум на 0.02",
            "OOB accuracy отличается от test accuracy менее чем на 0.02",
            "Показано, что city/agent имеют высокий impurity и почти нулевой permutation",
            "В выводе объяснено, какую важность выбрать для отбора признаков",
        ],
        solution_name="m3_t01_random_forest",
    ),
    task(
        task_id="m3-t02",
        module="m3",
        level="basic",
        title="LightGBM: early stopping останавливает бустинг на 87 деревьях",
        tags=["LightGBM", "boosting", "early stopping", "logloss"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Градиентный бустинг строит деревья последовательно, каждое
исправляет ошибки предыдущих. LightGBM растёт leaf-wise: выбирает лист с
наибольшим выигрышем, поэтому при большом <code>num_leaves</code> быстро
переобучается. Early stopping останавливает обучение, когда validation
метрика перестаёт улучшаться.</p>
<p><b>Зачем.</b> 1 000 деревьев без контроля на credit дают train AUC 1.000,
valid 0.868, test 0.860: модель запомнила train. Early stopping на 87 деревьях
даёт test AUC 0.873 и logloss 0.224 против 0.313.</p>
<p><b>Польза.</b> Выбирается не «магическое» число деревьев, а точка, где
validation перестаёт улучшаться. Это одновременно регуляризация, экономия
времени и защита от переобучения.</p>
<p><b>Когда.</b> Почти всегда в бустинге, когда есть отдельная validation.
Если данных мало, early stopping можно совмещать с CV (early stopping внутри
фолда) или использовать фиксированное число деревьев из CV.</p>
<p><b>По умолчанию.</b> <code>n_estimators=100</code>, early stopping выключен.
В <code>lgb.train</code> нужны <code>valid_sets</code> и
<code>callbacks=[lgb.early_stopping(...)]</code>; <code>best_iteration</code>
потом используется для предсказания.</p>
""",
        condition="""
<p>Загрузите <code>datasets/credit_default.csv</code>, отсортируйте по дате.
Сделайте 60/20/20 train/validation/test. Категории — <code>dtype="category"</code>.</p>
<ol>
<li>Обучите LightGBM 1 000 деревьев без early stopping
(<code>lr=0.05, num_leaves=31, min_data_in_leaf=20</code>).</li>
<li>Обучите вторую модель с <code>num_boost_round=2000</code>,
<code>valid_sets=[valid]</code>, <code>early_stopping(50)</code>.</li>
<li>Для обеих выведите train/valid/test AUC, test logloss и
<code>best_iteration</code>.</li>
<li>Объясните, почему train AUC 1.0 — не достижение, и как early stopping
связан с bias-variance.</li>
</ol>
<p>Ожидаемый порядок: base test AUC 0.860 / logloss 0.313; early stop на 87,
test AUC 0.873 / logloss 0.224.</p>
""",
        hints=[
            "`lgb.Dataset(..., categorical_feature=...)` — самый простой способ отдать категории нативно.",
            "`callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]`; `best_iteration` появится после fit.",
            "Не подбирайте число деревьев по test: validation должна быть отдельной.",
        ],
        acceptance=[
            "Base train AUC > 0.99",
            "Early stopping best_iteration &lt; 500",
            "Early test AUC выше base, test logloss ниже base",
            "В выводе объяснена роль validation",
        ],
        solution_name="m3_t02_lightgbm_early_stopping",
    ),
    task(
        task_id="m3-t03",
        module="m3",
        level="medium",
        title="CatBoost против LightGBM на 200 агентах и 50 городах",
        tags=["CatBoost", "LightGBM", "categorical", "ordered target statistics"],
        datasets=["churn.csv"],
        theory="""
<p><b>Что это.</b> CatBoost — бустинг с ordered target statistics для
категорий: статистика категории считается по «прошлым» объектам, а не по
всей выборке, поэтому категория не подсматривает собственный target.
LightGBM тоже умеет категории, но использует свои split-критерии и
регуляризацию.</p>
<p><b>Зачем.</b> В churn 50 городов и 200 агентов; у части категорий мало
наблюдений. Наивное target encoding здесь утечёт, а one-hot раздует
размерность. CatBoost обрабатывает такие признаки из коробки.</p>
<p><b>Польза.</b> На одинаковом бюджете CatBoost даёт AUC 0.836 и logloss
0.390 против 0.799 и 0.489 у LightGBM. Цена — время: 4.5 с против 0.5 с.
Выбор зависит от бюджета и требований к качеству.</p>
<p><b>Когда.</b> Много high-cardinality категорий, мало данных на категорию,
нужно меньше ручного target encoding. LightGBM выигрывает по скорости и
на больших объёмах с хорошо настроенными категориями.</p>
<p><b>По умолчанию.</b> CatBoost <code>cat_features</code> нужно указать явно;
NaN в категориях не принимает — заполните строкой. LightGBM категории
принимает как <code>category</code> dtype, но high-cardinality требует
<code>cat_smooth</code>/<code>min_data_per_group</code>.</p>
""",
        condition="""
<p>Загрузите <code>datasets/churn.csv</code>, цель — <code>churned</code>.
Категориальные пропуски заполните строкой <code>"missing"</code>. Split 70/30.</p>
<ol>
<li>Обучите LightGBM 500 деревьев (<code>lr=0.05, num_leaves=31</code>) с
категориями через <code>dtype="category"</code>.</li>
<li>Обучите CatBoost 500 итераций (<code>lr=0.05, depth=6</code>) с
<code>cat_features=CHURN_CAT</code>.</li>
<li>Замерьте ROC-AUC, logloss и время обучения.</li>
<li>Объясните, почему CatBoost лучше на high-cardinality и в каких случаях
вы бы всё равно выбрали LightGBM.</li>
</ol>
<p>Ожидаемый порядок: LightGBM 0.799 / 0.489 / 0.5 с; CatBoost 0.836 /
0.390 / 4.5 с.</p>
""",
        hints=[
            "CatBoost не принимает NaN в cat_features: `fillna('missing').astype(str)`.",
            "Сравнивайте logloss, а не только AUC: он чувствителен к качеству вероятностей.",
            "Замеряйте время обучения, а не только инференса.",
        ],
        acceptance=[
            "CatBoost ROC-AUC выше LightGBM",
            "CatBoost logloss ниже LightGBM",
            "Показано время обоих и объяснён trade-off",
            "В выводе упомянуты ordered target statistics и ограничения",
        ],
        solution_name="m3_t03_catboost_vs_lightgbm",
    ),
    task(
        task_id="m3-t04",
        module="m3",
        level="medium",
        title="SHAP: base + вклады = log-odds, но не причинность",
        tags=["SHAP", "TreeSHAP", "beeswarm", "waterfall", "permutation"],
        datasets=["churn.csv"],
        theory="""
<p><b>Что это.</b> SHAP раскладывает предсказание модели на вклад каждого
признака относительно baseline: <code>prediction = base + sum(shap_values)</code>.
TreeSHAP считает это точно для деревьев и бустингов.</p>
<p><b>Зачем.</b> Нужно объяснить, почему конкретный клиент получил высокий
риск, и какие признаки глобально двигают модель. SHAP даёт и глобальную
картину (beeswarm), и локальную (waterfall).</p>
<p><b>Польза.</b> Видно направление и силу вклада: tenure снижает риск,
support_tickets повышает. Но SHAP объясняет модель, а не причинность:
коррелированные и высококардинальные признаки могут получать большой вклад,
не влияя на качество.</p>
<p><b>Когда.</b> Для отладки модели, разговора с бизнесом, проверки на утечки
и странные признаки. Не для доказательства «если убрать признак, риск
упадёт» — для этого нужен эксперимент.</p>
<p><b>По умолчанию.</b> Для деревьев используйте <code>shap.TreeExplainer</code>;
для линейных моделей — LinearExplainer. SHAP-значения зависят от фона и
версии модели, их нельзя сравнивать между разными моделями без оговорок.</p>
""",
        condition="""
<p>Загрузите <code>datasets/churn.csv</code>, обучите LightGBM 400 деревьев
на 75% train. Возьмите случайные 800 объектов test.</p>
<ol>
<li>Посчитайте <code>shap.TreeExplainer</code> и средний <code>|SHAP|</code>
по признакам; выведите top-8.</li>
<li>Для клиента с максимальной вероятностью оттока проверьте аддитивность:
<code>base + sum(shap)</code> против <code>raw_score</code>.</li>
<li>Постройте beeswarm и waterfall; сохраните графики.</li>
<li>Сравните top-8 SHAP с permutation importance. Объясните, почему
<code>agent_id</code> и <code>city</code> высоко в SHAP и низко в permutation.</li>
<li>Сформулируйте, какие выводы можно и нельзя делать из SHAP.</li>
</ol>
<p>Ожидаемый порядок: top SHAP — tenure, support_tickets, contract_type;
agent_id SHAP ≈ 0.54 при permutation ≈ 0.00.</p>
""",
        hints=[
            "`explainer(X_sample)` возвращает Explanation; `values` может быть 2D или 3D — для бинарки берите класс 1.",
            "Аддитивность проверяйте на `raw_score=True`, а не на вероятности.",
            "Permutation importance считайте на той же test-выборке, иначе сравнение нечестное.",
        ],
        acceptance=[
            "Аддитивность выполняется с точностью 1e-3",
            "Top-3 SHAP содержит tenure/support/contract",
            "Показано расхождение SHAP и permutation для city/agent",
            "Сохранены beeswarm и waterfall, вывод разделяет объяснение и причинность",
        ],
        solution_name="m3_t04_shap",
    ),
    task(
        task_id="m3-t05",
        module="m3",
        level="hard",
        title="Тюнинг LightGBM: CV +0.013, тест +0.003",
        tags=["hyperparameter tuning", "RandomizedSearchCV", "budget", "CV"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Подбор гиперпараметров — поиск по сетке/распределению с
оценкой на CV. RandomizedSearchCV берёт случайные комбинации и часто
эффективнее полного перебора при том же бюджете.</p>
<p><b>Зачем.</b> Дефолты LightGBM редко оптимальны: <code>num_leaves=31</code>
и <code>n_estimators=300</code> могут переобучаться или недоучиваться.
Но поиск по test — самообман, а большой бюджет может подогнать CV-шум.</p>
<p><b>Польза.</b> 8 кандидатов × 3 фолда подняли CV AUC с 0.865 до 0.878, а
test — только с 0.865 до 0.869. Вы видите реальный прирост и понимаете,
что часть CV-улучшения — шум фолдов.</p>
<p><b>Когда.</b> Когда есть бюджет и baseline; сначала фиксируйте
preprocessing и split, потом тюньте. Сравнивайте не только AUC, но и
logloss/время/устойчивость.</p>
<p><b>По умолчанию.</b> Hyperparameter tuning по умолчанию не включён; модель
использует дефолты. Всегда отделяйте test и не выбирайте по нему
гиперпараметры.</p>
""",
        condition="""
<p>Загрузите <code>datasets/credit_default.csv</code>, цель — <code>defaulted</code>.
Split 75/25; категории — <code>dtype="category"</code>.</p>
<ol>
<li>Обучите baseline LightGBM (<code>n_estimators=300, lr=0.05,
num_leaves=31, min_child_samples=20</code>).</li>
<li>Запустите <code>RandomizedSearchCV</code> с 8 кандидатами и 3-фолдовым
StratifiedKFold по сетке:
<code>n_estimators</code> [200, 400], <code>learning_rate</code> [0.05, 0.10],
<code>num_leaves</code> [15, 31, 63], <code>min_child_samples</code> [20, 50].</li>
<li>Сравните CV AUC, test AUC, logloss и время; посчитайте CV-gain и
test-gain.</li>
<li>Объясните, почему test-gain меньше CV-gain и как выбирать бюджет
дальнейшего поиска.</li>
</ol>
<p>Ожидаемый порядок: base test 0.865; tuned CV 0.878, test 0.869;
CV-gain +0.013, test-gain +0.003; время ≈ 11 с.</p>
""",
        hints=[
            "Не запускайте `n_jobs=-1` и внутри LightGBM, и в поиске: будет oversubscription.",
            "Фиксируйте `random_state` и `cv`, иначе сравнение кандидатов бессмысленно.",
            "Если CV-gain сильно больше test-gain, проверьте, не перебираете ли вы слишком много кандидатов на малой выборке.",
        ],
        acceptance=[
            "Tuned test AUC ≥ baseline",
            "CV AUC > baseline, CV-gain > test-gain",
            "Время поиска &lt; 120 с, параметры и бюджет зафиксированы",
            "В выводе объяснена разница CV и test прироста",
        ],
        solution_name="m3_t05_tuning",
    ),
    task(
        task_id="m3-t06",
        module="m3",
        level="hard",
        title="Target encoding: 0.937 на CV и 0.875 после OOF",
        tags=["target encoding", "leakage", "OOF", "GroupKFold", "smoothing"],
        datasets=["credit_default.csv"],
        theory="""
<p><b>Что это.</b> Target encoding заменяет категорию средним target по ней.
Smoothing тянет редкие категории к prior: <code>(mean*count + prior*alpha)/(count+alpha)</code>.
OOF-encoding считает статистику только по train-фолду и применяет к validation.</p>
<p><b>Зачем.</b> <code>client_id</code> имеет 6 592 уровня; one-hot раздует
признаки, а naive encoding по всему train подсмотрит target каждой
validation-строки. CV AUC 0.937 — это память, а не обобщение.</p>
<p><b>Польза.</b> OOF снижает оценку до 0.875, GroupKFold и проверка на новых
клиентах дают ≈0.88. Вы видите, сколько «качества» было утечкой и как
построить честный target encoding.</p>
<p><b>Когда.</b> High-cardinality категории, где one-hot неэффективен:
клиенты, товары, агенты, адреса. Для ID, который не повторяется, encoding
бесполезен; для повторяющихся сущностей нужен group-aware OOF.</p>
<p><b>По умолчанию.</b> Pandas groupby включает текущую строку; KFold OOF
всё ещё может оставить того же клиента в train-фолде. Для сущностей нужен
GroupKFold, а ещё лучше — ordered target statistics (CatBoost).</p>
""",
        condition="""
<p>Загрузите <code>datasets/credit_default.csv</code>, цель — <code>defaulted</code>,
категория для encoding — <code>client_id</code>, группа — тоже
<code>client_id</code>. Остальные признаки — <code>CREDIT_NUM + CREDIT_CAT</code>.</p>
<ol>
<li><b>Naive:</b> посчитайте сглаженное среднее target по всему train
(<code>alpha=20</code>), добавьте колонку <code>client_te</code> и оцените
5-фолдовым StratifiedKFold.</li>
<li><b>OOF:</b> для каждого фолда считайте encoding только по train-фолду,
применяйте к validation; оцените CV.</li>
<li><b>Group OOF:</b> то же, но GroupKFold по <code>client_id</code>.</li>
<li><b>Новые клиенты:</b> GroupShuffleSplit 75/25, encoding по train,
неизвестные — prior.</li>
<li>Сравните четыре числа и объясните, где утечка.</li>
</ol>
<p>Ожидаемый порядок: naive 0.937, OOF 0.875, Group OOF 0.880, новые
клиенты 0.882.</p>
""",
        hints=[
            "Для клиента с одной заявкой naive encoding равен target — это крайний случай утечки.",
            "В OOF для train-строк нельзя использовать их собственный target; считайте encoding по train-фолду и применяйте к validation.",
            "GroupKFold нужен, потому что один клиент может иметь несколько заявок в разных фолдах.",
        ],
        acceptance=[
            "Naive CV превышает OOF минимум на 0.04",
            "Group OOF отличается от holdout на новых клиентах не более чем на 0.02",
            "Group OOF > 0.85",
            "В выводе объяснены smoothing, OOF и group-aware split",
        ],
        solution_name="m3_t06_target_encoding",
    ),
]
