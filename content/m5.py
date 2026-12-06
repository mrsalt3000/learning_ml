"""Модуль 5. Жизненный цикл модели."""

from __future__ import annotations

from .base import task

TASKS_M5 = [
    task(
        task_id="m5-t01",
        module="m5",
        level="basic",
        title="CRISP-DM и acceptance gate: что должно быть готово до деплоя",
        tags=["CRISP-DM", "acceptance gate", "baseline", "артефакты"],
        datasets=["lifecycle_stream.csv"],
        theory="""
<p><b>Что это.</b> Жизненный цикл модели — это не только обучение. CRISP-DM
разбивает проект на шесть этапов: business understanding, data understanding,
data preparation, modeling, evaluation, deployment. У каждого этапа есть
артефакт: business case, data dictionary, pipeline, validation report,
deployment plan, monitoring plan.</p>
<p><b>Зачем.</b> Без acceptance gate модель «с хорошим AUC» уходит в прод, а
потом выясняется, что порог не выбран, стоимость ошибок не посчитана, а
признак недоступен online. Гейт — это список проверок, который отделяет
исследование от эксплуатации.</p>
<p><b>Польза.</b> На validation logistic даёт AUC 0.785 и recall 0.562 при
пороге 0.30; стоимость 2.04 млн против 4.41 млн у «все останутся». Это
проверяемое решение, а не ощущение «модель хорошая».</p>
<p><b>Когда.</b> Перед каждым деплоем и перед каждым крупным изменением
признаков. Для учебного проекта — один раз, чтобы увидеть, какие артефакты
обычно забывают.</p>
<p><b>По умолчанию.</b> Ноутбук с моделью не содержит business case, data
dictionary и monitoring plan. Их нужно создавать отдельно; гейт не появится
сам.</p>
""",
        condition="""
<p>Загрузите <code>datasets/lifecycle_stream.csv</code>. Это 16 недель заявок:
<code>train</code> (1–6), <code>validation</code> (7–8), затем online-периоды.</p>
<ol>
<li>Обучите логистическую регрессию на <code>train</code> по
<code>LIFECYCLE_NUM + LIFECYCLE_CAT</code>.</li>
<li>На validation посчитайте ROC-AUC, recall, precision и стоимость при пороге
0.30. Стоимость: FN=5000, FP=200. Сравните с dummy «все останутся».</li>
<li>Соберите таблицу артефактов по шести этапам CRISP-DM.</li>
<li>Сформулируйте acceptance gate и решите: PASS или FAIL.</li>
</ol>
<p>Ожидаемый порядок: validation AUC ≈ 0.785, recall ≈ 0.562, cost ≈ 2.04 млн,
dummy cost ≈ 4.41 млн.</p>
""",
        hints=[
            "Фильтруйте по `split`, а не по номеру недели: так условие не разъедется с данными.",
            "Порог выбирайте на validation, тест/online не трогайте.",
            "Dummy cost = число реальных churn × 5000: все остались, никого не поймали.",
        ],
        acceptance=[
            "Validation ROC-AUC ≥ 0.78",
            "Recall при пороге 0.30 ≥ 0.50",
            "Cost < 60% от dummy cost",
            "Таблица артефактов содержит все 6 этапов CRISP-DM",
        ],
        solution_name="m5_t01_crisp_dm_gate",
    ),
    task(
        task_id="m5-t02",
        module="m5",
        level="basic",
        title="Offline 0.778, online 0.723: monthly_fee записали в тысячах",
        tags=["training-serving skew", "feature contract", "units", "shadow"],
        datasets=["lifecycle_stream.csv"],
        theory="""
<p><b>Что это.</b> Training-serving skew — расхождение между тем, как признак
считался при обучении и как он приходит в прод. Причины: единицы измерения,
разные SQL-запросы, timezone, округление, schema drift, разный порядок
join'ов.</p>
<p><b>Зачем.</b> В lifecycle-датасете offline-модель видит
<code>monthly_fee</code> в рублях, а online-пайплайн в неделях 9–10 записал
<code>monthly_fee_logged</code> в тысячах. Модель не «сломалась» — сломался
контракт признака.</p>
<p><b>Польза.</b> На shadow AUC падает с 0.778 до 0.723, средняя вероятность
— с 0.208 до 0.069, recall@0.5 — с 0.296 до 0.034. Исправление
<code>×1000</code> возвращает метрики без переобучения.</p>
<p><b>Когда.</b> При каждом новом источнике, после изменения ETL, при
переходе batch → online, при смене команды, которая владеет признаком.
Проверка — сравнение распределений и скоринг shadow.</p>
<p><b>По умолчанию.</b> Ни sklearn, ни бустинг не знают единицы измерения.
Схема/контракт признака и проверка диапазона — отдельный слой, не модель.</p>
""",
        condition="""
<p>Обучите LightGBM на <code>split == "train"</code> по
<code>LIFECYCLE_ALL</code>. Оцените shadow-недели 9–10 тремя способами:</p>
<ol>
<li>с правильным <code>monthly_fee</code>;</li>
<li>с <code>monthly_fee_logged</code> вместо <code>monthly_fee</code>;</li>
<li>с исправлением <code>monthly_fee_logged × 1000</code>.</li>
</ol>
<p>Для каждого выведите AUC, recall@0.5, среднюю вероятность и стоимость
(FN=5000, FP=200). Покажите медианы <code>monthly_fee</code> и
<code>monthly_fee_logged</code> и их отношение. Объясните, почему AUC падает
умеренно, а решение — сильно.</p>
<p>Ожидаемый порядок: 0.778 / 0.296 / 0.208 / 2.97 млн; 0.723 / 0.034 /
0.069 / 4.03 млн; после ×1000 — снова 0.778.</p>
""",
        hints=[
            "Сравните медианы: 58.8 и 0.0588 — отношение ровно 1000.",
            "Для логистической модели масштаб признака часто меняет не столько AUC, сколько калибровку и recall.",
            "Не переобучайте модель на «сломанных» значениях: сначала почините контракт признака.",
        ],
        acceptance=[
            "AUC с logged < AUC с correct − 0.02",
            "Recall@0.5 с logged < 0.10, с correct > 0.20",
            "Средняя вероятность logged < 0.10 < correct",
            "После ×1000 AUC отличается от correct < 0.01",
        ],
        solution_name="m5_t02_offline_online",
    ),
    task(
        task_id="m5-t03",
        module="m5",
        level="medium",
        title="Утечка в shadow: offline AUC 1.0, online 0.46",
        tags=["leakage", "post-outcome", "shadow", "model promotion"],
        datasets=["lifecycle_stream.csv"],
        theory="""
<p><b>Что это.</b> Post-outcome утечка — признак, который появляется после
события. В lifecycle-датасете <code>exit_survey_score</code> заполняется
только у ушедших и только в offline-периоде; в online его нет.</p>
<p><b>Зачем.</b> Offline-дерево с этим признаком даёт validation AUC 1.0:
оно определяет не риск, а факт заполнения опроса. В shadow AUC падает до
0.46 — модель не переносится в прод.</p>
<p><b>Польза.</b> Shadow-контур ловит утечку до пользователей. Сравнение
offline/online на одних и тех же запросах — обязательный шаг перед canary.</p>
<p><b>Когда.</b> Перед промоушеном любой модели; особенно если в признаки
попали поля «причина оттока», «дата закрытия», «результат опроса», суммы
после события.</p>
<p><b>По умолчанию.</b> Бустинг не знает, что признак недоступен в момент
скоринга. Проверка доступности и shadow — ручной этап жизненного цикла.</p>
""",
        condition="""
<p>Обучите два LightGBM на <code>train</code>:</p>
<ul>
<li><b>clean</b> — <code>LIFECYCLE_ALL</code>;</li>
<li><b>leaky</b> — те же плюс <code>exit_survey_score</code>.</li>
</ul>
<ol>
<li>Сравните AUC и recall на validation (7–8) и shadow (9–10).</li>
<li>Покажите долю непустого <code>exit_survey_score</code> по split и target.</li>
<li>Объясните, почему validation AUC 1.0 — красный флаг, а не победа.</li>
<li>Сформулируйте решение: промоутить или нет, что делать с признаком.</li>
</ol>
<p>Ожидаемый порядок: clean 0.776/0.778, leaky 1.000/0.458.</p>
""",
        hints=[
            "Смотрите не только AUC, но и `mean_pred`: у leaky в shadow он падает почти до нуля.",
            "`groupby(['split','churn'])['exit_survey_score'].apply(lambda s: s.notna().mean())` покажет механизм.",
            "Shadow — это запись предсказаний без влияния на пользователя; идеальное место, чтобы поймать утечку.",
        ],
        acceptance=[
            "Leaky validation AUC > 0.97",
            "Leaky shadow AUC < 0.65",
            "Clean validation и shadow AUC > 0.75, разрыв < 0.06",
            "В выводе: не промоутить, удалить post-outcome признак, повторить shadow",
        ],
        solution_name="m5_t03_leakage_shadow",
    ),
    task(
        task_id="m5-t04",
        module="m5",
        level="medium",
        title="Canary и A/B: challenger лучше, но canary с ошибкой 3%",
        tags=["canary", "A/B", "champion/challenger", "bootstrap", "guardrail"],
        datasets=["lifecycle_stream.csv"],
        theory="""
<p><b>Что это.</b> Shadow — challenger считает, но не влияет на пользователя.
Canary — малая доля трафика на challenger с контролем ошибок и latency. A/B —
рандомизированное сравнение champion и challenger на достаточной выборке.</p>
<p><b>Зачем.</b> Нельзя переключать весь трафик по одному offline AUC. Нужны
последовательные ворота: shadow → canary → A/B, с guardrail-метриками
(ошибки, latency) и статистической неопределённостью.</p>
<p><b>Польза.</b> В canary challenger даёт AUC 0.800 против 0.744, но ошибка
1.4% против 0.14%, а на неделе 12 — 3.0%. В A/B challenger выигрывает по AUC
на 0.041 (95% CI 0.026–0.055) и по стоимости, latency 83 мс в SLA. Решение:
пауза canary, фикс бага, затем промоушен; champion — для rollback.</p>
<p><b>Когда.</b> При любом изменении модели, фичей или порога, которое
затрагивает пользователя. A/B — когда нужна причинная оценка эффекта, а не
только качество ранжирования.</p>
<p><b>По умолчанию.</b> Прямой деплой «победителя offline» — не A/B. Доля
трафика, длительность и guardrails задаются заранее, иначе результат
неинтерпретируем.</p>
""",
        condition="""
<p>Champion — legacy-скоринг на <code>LIFECYCLE_LEGACY</code> (tenure,
contract, support), обученный на <code>train</code>. Challenger — LightGBM на
<code>LIFECYCLE_ALL</code>, обученный на неделях 1–10.</p>
<ol>
<li><b>Canary</b> (недели 11–12): для champion и challenger выведите n, AUC,
recall@0.5, error rate, p95 latency. Отдельно посчитайте error rate
challenger на неделе 12.</li>
<li><b>A/B</b> (недели 13–14): AUC, precision, recall, cost@0.3, bootstrap
95% CI для разницы AUC, p95 latency.</li>
<li>Проверьте guardrails: canary error, latency SLA 100 мс.</li>
<li>Сформулируйте решение по rollout: promote / pause / rollback.</li>
</ol>
<p>Ожидаемый порядок: canary 0.744 vs 0.800, error 0.14% vs 1.39%, week12
3.0%; A/B 0.732 vs 0.773, diff +0.041, CI [0.026; 0.055], cost 1.79 vs 1.42 млн.</p>
""",
        hints=[
            "Canary-группы сильно неравны: champion ~3567, challenger ~433; не сравнивайте абсолютные числа без n.",
            "Bootstrap resampling делайте по строкам A/B, а не по агрегатам.",
            "Guardrail важнее среднего AUC: ошибка 3% останавливает rollout, даже если AUC вырос.",
        ],
        acceptance=[
            "Challenger A/B AUC выше champion минимум на 0.02",
            "Bootstrap CI разницы AUC не включает 0",
            "Challenger cost@0.3 ниже champion",
            "Canary: challenger error > 1%, champion < 0.5%, week12 > 2%",
            "p95 latency challenger < 100 мс; решение содержит pause/promote/rollback",
        ],
        solution_name="m5_t04_canary_ab",
    ),
    task(
        task_id="m5-t05",
        module="m5",
        level="hard",
        title="Data drift или concept drift: PSI высокий, AUC упал",
        tags=["data drift", "concept drift", "PSI", "calibration", "delayed labels"],
        datasets=["lifecycle_stream.csv"],
        theory="""
<p><b>Что это.</b> Data drift (covariate shift) — меняется распределение
признаков P(X), зависимость P(y|X) остаётся. Concept drift — меняется сама
зависимость P(y|X), даже если признаки выглядят как раньше.</p>
<p><b>Зачем.</b> Лечение разное. При data drift модель может оставаться
хорошей по ранжированию, но калибровка уезжает; помогают обновление
диапазонов, калибровка, иногда retrain. При concept drift нужен retrain на
новых метках, потому что старые правила риска больше неверны.</p>
<p><b>Польза.</b> PSI по support/fee показывает data drift на неделях 11–13,
но AUC держится 0.80, а средняя вероятность совпадает с фактом. На неделе 14
PSI низкий, а AUC падает до 0.684 и модель переоценивает churn на 0.127 —
это concept drift.</p>
<p><b>Когда.</b> В мониторинге постоянно: PSI/KS по ключевым признакам,
AUC/калибровка по созревшим меткам, распределение скоров как proxy. Отдельно
проверять, не смешаны ли оба типа.</p>
<p><b>По умолчанию.</b> PSI не различает data и concept drift сам по себе.
Нужны метки (пусть и с задержкой) и сравнение P(y|X), а не только P(X).</p>
""",
        condition="""
<p>Обучите полный logistic на <code>train</code> (недели 1–6). Для недель
9–16 постройте таблицу:</p>
<ul>
<li>PSI для <code>support_tickets_90d</code> и <code>monthly_fee</code>
относительно train;</li>
<li>AUC по созревшим меткам (<code>label_available == 1</code>);</li>
<li>средняя предсказанная вероятность, фактический churn и calibration gap.</li>
</ul>
<p>Постройте график PSI/AUC/gap, отметьте недели 11 и 14. Определите, где
data drift, где concept drift, и объясните доказательства.</p>
<p>Ожидаемый порядок: неделя 11 PSI 0.455/0.256, AUC 0.807, gap 0.002;
неделя 14 PSI 0.002/0.006, AUC 0.684, gap +0.127; недели 15–16 — метки ещё
не созрели.</p>
""",
        hints=[
            "PSI считайте по биннингу, построенному на train, иначе сравнение бессмысленно.",
            "`label_available` показывает, какие недели уже можно оценивать; не подставляйте будущие метки.",
            "Concept drift — это когда PSI низкий, а AUC/калибровка плохие.",
        ],
        acceptance=[
            "Неделя 11: PSI support > 0.20, AUC > 0.75, |gap| < 0.05",
            "Неделя 14: AUC < 0.72, PSI support < 0.05, gap > 0.10",
            "Для недель 15–16 явно показано n/a по меткам",
            "Сохранён график, вывод разделяет data drift и concept drift",
        ],
        solution_name="m5_t05_data_vs_concept_drift",
    ),
    task(
        task_id="m5-t06",
        module="m5",
        level="hard",
        title="Мониторинг: 5 алертов, retrain и rollback без паники",
        tags=["monitoring", "delayed labels", "alerts", "retrain", "rollback"],
        datasets=["lifecycle_stream.csv"],
        theory="""
<p><b>Что это.</b> Мониторинг — набор слоёв: data quality, drift, performance,
business. Метки приходят с задержкой, поэтому нельзя ждать только AUC;
нужны proxy-метрики (распределение скоров, latency, error, доля положительных)
и явные пороги алертов.</p>
<p><b>Зачем.</b> В lifecycle-датасете пять разных событий: ошибка единиц
(недели 9–10), data drift (11–13), canary-баг (12), concept drift (14) и
отсутствие меток (15–16). Один общий алерт «модель сломалась» не помогает
выбрать действие.</p>
<p><b>Польза.</b> Мониторинговая таблица показывает, что чинить: pipeline,
калибровку, сервер canary или модель. Решение о retrain/rollback опирается
на тип алерта, а не на страх.</p>
<p><b>Когда.</b> С первого дня продакшена. До появления меток работают
data quality/drift/proxy; после — performance и business-метрики.</p>
<p><b>По умолчанию.</b> Дашборд с latency не заменяет мониторинг качества.
Алерты и runbook (что делать при каждом типе) задаются заранее.</p>
""",
        condition="""
<p>Используйте champion logistic из M5-T05. Постройте таблицу недель 9–16:</p>
<ul>
<li>отношение медиан <code>monthly_fee_logged / monthly_fee</code>;</li>
<li>PSI support/fee;</li>
<li>AUC и calibration gap по созревшим меткам;</li>
<li>canary error challenger на неделях 11–12;</li>
<li>список алертов.</li>
</ul>
<p>Правила алертов:</p>
<ul>
<li><code>pipeline_unit</code> — fee_ratio &lt; 0.01;</li>
<li><code>data_drift</code> — PSI > 0.20;</li>
<li><code>canary_error</code> — canary error > 2%;</li>
<li><code>concept_drift</code> — AUC &lt; 0.72 при созревших метках;</li>
<li><code>labels_unavailable</code> — метки ещё не созрели.</li>
</ul>
<p>Сохраните таблицу в <code>artifacts/m5_t06_monitoring.csv</code> и
сформулируйте план: что чинить, когда retrain, когда rollback.</p>
<p>Ожидаемые алерты: pipeline_unit 9–10, data_drift 11–13, canary_error 12,
concept_drift 14, labels_unavailable 15–16.</p>
""",
        hints=[
            "Не ставьте `concept_drift` на неделю 11: там высокий PSI, но AUC и калибровка в норме.",
            "Сначала почините единицы fee — иначе все последующие метрики считаются по сломанному признаку.",
            "Retrain без созревших меток — это гадание; в недели 15–16 используйте proxy и ждите labels.",
        ],
        acceptance=[
            "Алерты pipeline_unit на неделях 9 и 10",
            "data_drift на 11, canary_error на 12, concept_drift на 14",
            "На 11 нет concept_drift; на 15–16 есть labels_unavailable",
            "Сохранён CSV, план содержит фикс pipeline, pause canary, retrain+shadow+A/B, rollback",
        ],
        solution_name="m5_t06_monitoring_retrain",
    ),
]
