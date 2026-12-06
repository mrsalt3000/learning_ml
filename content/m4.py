"""Модуль 4. Кластеризация и PCA."""

from __future__ import annotations

from .base import task

TASKS_M4 = [
    task(
        task_id="m4-t01",
        module="m4",
        level="basic",
        title="KMeans без масштаба: 64% клиентов в одном кластере",
        tags=["KMeans", "scaling", "log1p", "segmentation"],
        datasets=["customers_rfm.csv"],
        theory="""
<p><b>Что это.</b> KMeans минимизирует сумму квадратов расстояний до
центроидов. Признаки с большим разбросом доминируют: <code>monetary_total</code>
измеряется сотнями тысяч, <code>recency_days</code> — десятками/сотнями.</p>
<p><b>Зачем.</b> На сырых RFM 64% клиентов падают в один кластер: алгоритм
делит в первую очередь по денежной сумме, а recency/frequency почти не
участвуют. Это не сегментация поведения, а сортировка по чеку.</p>
<p><b>Польза.</b> StandardScaler выравнивает масштабы, log1p сжимает тяжёлый
хвост monetary. ARI с бизнес-разметкой растёт с 0.24 до 0.89, крупнейший
кластер — 25% вместо 64%, профили становятся интерпретируемыми.</p>
<p><b>Когда.</b> Всегда для KMeans/KNN/SVM и любых distance-based методов.
Для денежных и count-признаков с длинным хвостом сначала log1p, потом scale.
Деревьям это не нужно.</p>
<p><b>По умолчанию.</b> KMeans не масштабирует и не выбирает k. <code>n_init=10</code>
в новых sklearn, но <code>random_state</code> и preprocessing — ваша
ответственность.</p>
""",
        condition="""
<p>Загрузите <code>datasets/customers_rfm.csv</code>, признаки —
<code>RFM_FEATURES</code>. Скрытая разметка сегментов лежит в
<code>datasets/_ground_truth/rfm_segments.csv</code> и нужна только для
проверки.</p>
<ol>
<li>Запустите KMeans(k=5) на трёх вариантах: raw, StandardScaler,
<code>log1p + StandardScaler</code>.</li>
<li>Для каждого выведите silhouette, ARI с истиной, долю крупнейшего кластера.</li>
<li>Покажите профили (медианы) для log1p-варианта: recency, frequency,
monetary, discount, sessions.</li>
<li>Объясните, почему silhouette в raw-пространстве выше, но кластеризация
хуже — и почему эти silhouette нельзя сравнивать напрямую.</li>
</ol>
<p>Ожидаемый порядок: raw ARI 0.24, largest 0.64; StandardScaler ARI 0.79;
log1p+scale ARI 0.89, largest 0.25.</p>
""",
        hints=[
            "Сравнивайте ARI и профили, а не только silhouette: метрика в разных пространствах не сопоставима.",
            "`np.log1p(df.clip(lower=0))` безопасно для нулей и отрицательных значений.",
            "После KMeans профили считайте в исходных единицах, иначе их не понять бизнесу.",
        ],
        acceptance=[
            "Raw KMeans: крупнейший кластер > 50%",
            "log1p+scale: ARI ≥ raw ARI + 0.30",
            "log1p+scale: крупнейший кластер &lt; 35%, silhouette > 0.25",
            "Профили 5 сегментов выведены и названы",
        ],
        solution_name="m4_t01_kmeans_scaling",
    ),
    task(
        task_id="m4-t02",
        module="m4",
        level="basic",
        title="PCA: PC1 — STEM, PC2 — гуманитарный контраст",
        tags=["PCA", "explained variance", "loadings", "standardization"],
        datasets=["students_scores.csv"],
        theory="""
<p><b>Что это.</b> PCA ищет ортогональные направления максимальной дисперсии.
PC1 объясняет больше всего разброса, PC2 — следующий по остатку. Нагрузки
показывают, какие исходные признаки входят в компоненту.</p>
<p><b>Зачем.</b> В students 13 признаков: предметы, GPA, посещаемость, часы
учёбы. Они коррелированы блоками. PCA сжимает их в 2–4 компоненты и
показывает скрытую структуру: STEM-сила и гуманитарный контраст.</p>
<p><b>Польза.</b> 2 компоненты объясняют 53% дисперсии, 8 — 90%. PC1
загружен math/physics/programming, PC2 — history/literature/art. Это
позволяет визуализировать треки и убрать шум перед классификацией.</p>
<p><b>Когда.</b> Много коррелированных числовых признаков, нужна визуализация
или сжатие; перед distance-based моделями; для поиска аномалий через
reconstruction error. Не для интерпретации отдельных признаков.</p>
<p><b>По умолчанию.</b> PCA в sklearn не стандартизует данные. Без
масштабирования компоненты задаются признаками с большим разбросом
(например, study_hours), а не структурой корреляций. Всегда scale перед PCA.</p>
""",
        condition="""
<p>Загрузите <code>datasets/students_scores.csv</code>, признаки —
<code>STUDENT_FEATURES</code> (13 колонок). Пропуски — медиана, затем
StandardScaler.</p>
<ol>
<li>Обучите PCA и выведите explained variance ratio и накопленную долю для
первых 8 компонент.</li>
<li>Сколько компонент нужно для 90% дисперсии?</li>
<li>Выведите нагрузки PC1–PC4; объясните, что означают PC1 и PC2.</li>
<li>Постройте 2D scatter PC1–PC2 с цветом по <code>track</code> и scree plot.</li>
<li>Сравните с PCA без StandardScaler: какие признаки доминируют и почему
это хуже для интерпретации.</li>
</ol>
<p>Ожидаемый порядок: PC1 32.8%, PC2 20.2% (сумма 53%), 90% — 8 компонент;
PC1 — STEM, PC2 — humanities.</p>
""",
        hints=[
            "`pca.explained_variance_ratio_` — доля дисперсии; `components_` — нагрузки.",
            "Нагрузки — это корреляции признаков с компонентой; знак можно интерпретировать как направление.",
            "Для 90% используйте `np.argmax(np.cumsum(ratio) >= 0.9) + 1`.",
        ],
        acceptance=[
            "PC1 > 0.30, PC1+PC2 > 0.50, 90% требует 6–9 компонент",
            "PC1 загружен math/physics/programming, PC2 — history/literature/art",
            "Сохранены biplot и scree plot",
            "В выводе объяснено, почему PCA требует масштабирования",
        ],
        solution_name="m4_t02_pca_meaning",
    ),
    task(
        task_id="m4-t03",
        module="m4",
        level="medium",
        title="Выбор k: silhouette любит 4, бизнес — 5",
        tags=["KMeans", "elbow", "silhouette", "Davies-Bouldin", "stability"],
        datasets=["customers_rfm.csv"],
        theory="""
<p><b>Что это.</b> Выбор числа кластеров — компромисс между компактностью и
смыслом. Elbow смотрит на inertia, silhouette — на разделимость, Davies-Bouldin
и Calinski-Harabasz — на отношение разбросов. Стабильность проверяет, не
меняется ли разбиение от seed.</p>
<p><b>Зачем.</b> На RFM silhouette максимален при k=4 (0.336), но истинная
структура — 5 сегментов (ARI 0.89). Четыре кластера склеивают «китов» и
«лояльных» или «новых» и «скидочных», и бизнес теряет разные действия.</p>
<p><b>Польза.</b> Таблица метрик + стабильность + профили позволяют выбрать
k=5, даже если одна метрика против. KMeans при k=5 стабилен: ARI между
сидами 0.999.</p>
<p><b>Когда.</b> Всегда при кластеризации: метрики — фильтр, профили и
бизнес-смысл — решение. Если метрики согласованы, проще; если нет — смотрите
на устойчивость и интерпретируемость.</p>
<p><b>По умолчанию.</b> KMeans не выбирает k; silhouette требует ≥2 кластеров
и не работает с шумом. Elbow субъективен, особенно на размытых данных.</p>
""",
        condition="""
<p>Загрузите <code>datasets/customers_rfm.csv</code>, <code>RFM_FEATURES</code>,
<code>log1p + StandardScaler</code>. Для k=2…10 посчитайте:</p>
<ul>
<li>inertia, silhouette, Davies-Bouldin, Calinski-Harabasz;</li>
<li>ARI с истинной разметкой (только для проверки);</li>
<li>стабильность k=5: 10 запусков с разными seed, ARI к первому.</li>
</ul>
<p>Выведите таблицу, профили k=5, постройте elbow и silhouette. Объясните,
почему выбираете k=5, а не k=4, и что было бы, если бы бизнесу нужно было
ровно 4 сегмента.</p>
<p>Ожидаемый порядок: silhouette max k=4 (0.336), ARI max k=5 (0.890),
стабильность 0.999.</p>
""",
        hints=[
            "`silhouette_score` считайте на тех же scaled-признаках, на которых кластеризуете.",
            "Для стабильности сравнивайте `adjusted_rand_score(labels_seed0, labels_seedN)`.",
            "Профили — медианы в исходных единицах; z-score помогает увидеть форму, но не заменяет бизнес-смысл.",
        ],
        acceptance=[
            "Таблица k=2…10 с 4 метриками и ARI",
            "Silhouette max при k ≤ 4, ARI max при k = 5",
            "Стабильность k=5 > 0.90",
            "В выводе объяснено, почему метрика и бизнес-смысл расходятся",
        ],
        solution_name="m4_t03_choose_k",
    ),
    task(
        task_id="m4-t04",
        module="m4",
        level="medium",
        title="DBSCAN: кольцо, которое KMeans разрезает на дуги",
        tags=["DBSCAN", "density", "eps", "noise", "k-distance"],
        datasets=["delivery_points.csv"],
        theory="""
<p><b>Что это.</b> DBSCAN строит кластеры из плотных областей: core-точки
имеют ≥ <code>min_samples</code> соседей в радиусе <code>eps</code>, border-
точки лежат рядом, остальное — шум. KMeans ищет сферические кластеры и
требует k.</p>
<p><b>Зачем.</b> В delivery_points есть 4 плотных района, кольцо и равномерный
шум. KMeans с k=5 режет кольцо на дуги и склеивает районы; DBSCAN находит
кольцо целиком и помечает выбросы.</p>
<p><b>Польза.</b> DBSCAN не требует k, находит произвольные формы и явно
отделяет шум. ARI 0.936 против 0.696 у KMeans; 5% точек — шум, которые
не надо насильно относить к району.</p>
<p><b>Когда.</b> Пространственные данные, плотные районы, аномалии, неизвестное
число кластеров. Плохо работает при разной плотности кластеров и в
высокой размерности (distance concentration).</p>
<p><b>По умолчанию.</b> <code>eps=0.5</code>, <code>min_samples=5</code> — почти
никогда не подходят без настройки. eps выбирают по k-distance plot и смыслу
«какой радиус считается соседством».</p>
""",
        condition="""
<p>Загрузите <code>datasets/delivery_points.csv</code>, координаты
<code>x_km, y_km</code>. Истинные кластеры — в
<code>datasets/_ground_truth/delivery_clusters.csv</code> (только проверка).</p>
<ol>
<li>Постройте k-distance plot для <code>n_neighbors=8</code>; выберите eps
по «колену».</li>
<li>Запустите DBSCAN (например, eps=0.6, min_samples=8). Выведите число
кластеров, долю шума, silhouette без шума, ARI.</li>
<li>Сравните с KMeans(k=5) по ARI.</li>
<li>Постройте scatter с цветами кластеров и шумом.</li>
<li>Объясните, почему KMeans не может найти кольцо.</li>
</ol>
<p>Ожидаемый порядок: 5 кластеров, шум 5.1%, silhouette 0.601, ARI 0.936;
KMeans ARI 0.696.</p>
""",
        hints=[
            "k-distance — расстояние до k-го соседа; eps берут около «локтя» перед хвостом.",
            "Шум — это метка -1; silhouette считайте только по не-шуму.",
            "Не сравнивайте silhouette DBSCAN и KMeans напрямую: разные определения кластера.",
        ],
        acceptance=[
            "DBSCAN находит 5 кластеров, шум 3–10%",
            "ARI > 0.85 и выше KMeans минимум на 0.15",
            "Сохранён scatter и k-distance plot",
            "В выводе объяснены eps/min_samples и природа шума",
        ],
        solution_name="m4_t04_dbscan",
    ),
    task(
        task_id="m4-t05",
        module="m4",
        level="hard",
        title="PCA перед классификацией: +0.045 macro-F1, но CV выбрал не то k",
        tags=["PCA", "Pipeline", "leakage", "macro-F1", "reconstruction error"],
        datasets=["students_scores.csv"],
        theory="""
<p><b>Что это.</b> PCA можно поставить в Pipeline перед классификатором:
компоненты сжимают коррелированные признаки и убирают шум. k — гиперпараметр,
его выбирают по CV внутри Pipeline.</p>
<p><b>Зачем.</b> В students 13 признаков, часть — шум (PE, art). PCA(4)
поднимает test macro-F1 с 0.716 до 0.761. Но PCA(9) даёт 0.741: слишком
много компонент возвращает шум.</p>
<p><b>Польза.</b> Вы видите, что PCA — не «всегда лучше» и не «всегда хуже»:
эффект зависит от k и от данных. Pipeline гарантирует, что PCA fit'ится
только на train-фолде, без утечки.</p>
<p><b>Когда.</b> Много коррелированных признаков, мало данных, шумные
признаки. Если признаки уже независимы и интерпретируемы, PCA может только
навредить. Для деревьев PCA обычно не нужен.</p>
<p><b>По умолчанию.</b> PCA не выбирает k и не масштабирует. Если fit'ить
PCA на всех данных до split, CV станет оптимистичным. На малой выборке CV
плохо различает k=4 и k=9 — смотрите на разброс и отложенный тест.</p>
""",
        condition="""
<p>Загрузите <code>datasets/students_scores.csv</code>, цель — <code>track</code>,
признаки — <code>STUDENT_FEATURES</code>. Split 75/25 стратифицированно.</p>
<ol>
<li>Соберите Pipeline: медиана → StandardScaler → (PCA(k)) → LogisticRegression.</li>
<li>Для k=2…10 и варианта без PCA посчитайте CV macro-F1 (5 фолдов) на train
и test macro-F1.</li>
<li>Найдите лучшее k по CV и лучшее по test; сравните.</li>
<li>Объясните, почему CV и test могут выбрать разные k и что это значит для
маленькой выборки.</li>
<li>Посчитайте reconstruction error PCA(4) на test, покажите топ-5 объектов
и медиану.</li>
</ol>
<p>Ожидаемый порядок: all features test 0.716; PCA(4) test 0.761; CV выбирает
k=9 (test 0.741); медиана reconstruction error ≈ 0.46, топ ≈ 1.06.</p>
""",
        hints=[
            "PCA должен быть внутри Pipeline: иначе scaler/PCA увидят test.",
            "CV macro-F1 на 1 125 строках шумит; разница 0.01 между k может быть случайной.",
            "Reconstruction error — это RMSE между scaled-объектом и его проекцией; высокие значения — кандидаты в аномалии.",
            "Не выбирайте k по test: если CV-разница между k=4 и k=9 в пределах шума, предпочтите более простое k и объясните, почему test не должен быть аргументом выбора.",
        ],
        acceptance=[
            "Лучшее по test k в диапазоне 3–6, test macro-F1 ≥ all features + 0.02",
            "Показано, что CV-best k отличается от test-best",
            "PCA fit'ится внутри Pipeline, без утечки",
            "Reconstruction error посчитан на test, топ-5 выведен",
        ],
        solution_name="m4_t05_pca_pipeline",
    ),
    task(
        task_id="m4-t06",
        module="m4",
        level="hard",
        title="End-to-end RFM: 16% клиентов дают 54% выручки",
        tags=["RFM", "segmentation", "KMeans", "Ward", "stability", "business"],
        datasets=["customers_rfm.csv"],
        theory="""
<p><b>Что это.</b> Полный цикл сегментации: RFM-признаки, log1p+scale, выбор k,
профили, стабильность, сравнение алгоритмов и назначение новых клиентов.</p>
<p><b>Зачем.</b> Отдельные метрики не отвечают на вопрос «что делать». Нужны
сегменты с именами, размером, долей выручки и действиями: удержать китов,
реактивировать at-risk, не тратить скидку на лояльных.</p>
<p><b>Польза.</b> KMeans k=5 даёт 5 сегментов: whales 16% клиентов / 54%
выручки, loyal 22% / 26%, at-risk 20% / 11%, discount 17% / 8%, new 25% / 2%.
Стабильность 0.999, Ward даёт похожую картину (ARI 0.86).</p>
<p><b>Когда.</b> Когда нужна сегментация для маркетинга/CRM, а не просто
учебный scatter. Обязательно проверяйте устойчивость и профили; сегменты
должны быть действенными.</p>
<p><b>По умолчанию.</b> KMeans не даёт имена сегментам и не проверяет
стабильность. Названия и действия — работа аналитика с бизнесом; алгоритм
только предлагает структуру.</p>
""",
        condition="""
<p>Загрузите <code>datasets/customers_rfm.csv</code>, <code>RFM_FEATURES</code>.
Скрытая разметка — только для проверки.</p>
<ol>
<li>Соберите preprocessing: <code>log1p</code> + StandardScaler.</li>
<li>Запустите KMeans(k=5); посчитайте silhouette, ARI с истиной, стабильность
по 10 сидам.</li>
<li>Постройте профили: медианы признаков, число клиентов, доля клиентов,
доля выручки. Назовите сегменты.</li>
<li>Сравните с AgglomerativeClustering(Ward, k=5): silhouette и ARI между
разбиениями.</li>
<li>Обучите на первых 3 900 клиентах, назначьте последние 100 через
<code>predict</code>; сохраните таблицу <code>customer_id, cluster, segment</code>.</li>
</ol>
<p>Ожидаемый порядок: silhouette 0.297, ARI 0.890, stability 0.999,
Ward ARI 0.858; whales 15.9% клиентов / 53.7% выручки.</p>
""",
        hints=[
            "Считайте выручку как сумму `monetary_total` по кластеру, а не среднее.",
            "Для назначения новых используйте `model.predict(new_scaled)`, не переобучайте KMeans.",
            "Профили в исходных единицах: log1p и z-score нужны для алгоритма, но не для бизнеса.",
        ],
        acceptance=[
            "Silhouette > 0.25, минимальная доля сегмента > 10%",
            "Максимальная доля выручки > 40%, сегменты названы",
            "Стабильность > 0.90, Ward ARI > 0.70",
            "Сохранена таблица сегментов и назначены 100 новых клиентов",
        ],
        solution_name="m4_t06_segmentation",
    ),
]
