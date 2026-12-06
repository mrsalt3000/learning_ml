"""Генерация 30 учебных ноутбуков из контент-пакета.

Запуск:
    .venv/bin/python notebooks/make_notebooks.py

Ноутбуки создаются заново из content/m1.py … m4.py. Это удобно: если
поправить теорию или условие, достаточно перегенерировать набор.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from content.base import LEVELS  # noqa: E402
from content.tasks import MODULES, TASKS, module_tasks  # noqa: E402

NOTEBOOKS = Path(__file__).resolve().parent
KERNEL = {
    "display_name": "Python (learning_ml)",
    "language": "python",
    "name": "learning-ml",
}
LANGUAGE_INFO = {"name": "python", "version": "3.12"}


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def notebook_name(task: dict) -> str:
    return Path(task["solution_file"]).stem + ".ipynb"


def strip_script(text: str) -> str:
    text = text.replace("from __future__ import annotations\n", "")
    text = re.sub(
        r'\nif __name__ == [\'"]__main__[\'"]:\n\s+main\(\)\s*$',
        "\n",
        text,
    )
    return text.rstrip()


BOOTSTRAP = """
from pathlib import Path
import sys


def find_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "datasets").is_dir() and (candidate / "content").is_dir():
            return candidate
    raise RuntimeError("Не найден корень learning_ml: запустите ноутбук из папки проекта")


ROOT = find_project_root()
sys.path.insert(0, str(ROOT / "solutions"))

import pandas as pd
from common import load

pd.set_option("display.max_columns", 80)
print("Корень проекта:", ROOT)
"""


def build_task_notebook(task: dict, index: int) -> nbf.NotebookNode:
    module = next(m for m in MODULES if m["id"] == task["module"])
    dataset = task["datasets"][0]
    prefix = task["id"].replace("-", "_")
    artifact_plots = sorted((ROOT / "artifacts").glob(f"{prefix}*.png"))

    cells = [
        md(
            f"""
# {task['id'].upper()}. {task['title']}

**Модуль:** M{module['number']}. {module['title']}  
**Уровень:** {LEVELS[task['level']]}  
**Датасет:** `{dataset}`  
**Теги:** {', '.join('`' + tag + '`' for tag in task['tags'])}

> Это учебный ноутбук. Сначала прочитайте теорию и условие, попробуйте решить
> сами, затем откройте подсказки и reference-решение.
"""
        ),
        md("## Теория\n\n" + task["theory"]),
        md("## Условие\n\n" + task["condition"]),
        md(
            """
## Данные

Эта ячейка находит корень проекта, добавляет `solutions/` в `sys.path` и
загружает общий помощник `common`. Её нужно выполнить первой.
"""
        ),
        code(BOOTSTRAP),
        md(f"Посмотрим на `{dataset}`: размер таблицы и первые строки."),
        code(
            f"""
df = load("{dataset}")
print("shape:", df.shape)
df.head()
"""
        ),
        md(
            """
## Твоя попытка

Напишите здесь своё решение. Начните с загрузки данных, split и одной
baseline-модели. Не подглядывайте в reference-решение до первой попытки.
"""
        ),
        code(
            """
# Ваш код здесь.
# Например:
# X = ...
# y = ...
# X_train, X_test, y_train, y_test = ...
"""
        ),
        md(
            "## Подсказки\n\n"
            + "\n\n".join(
                f"<details>\n<summary>Подсказка {i}</summary>\n\n{hint}\n\n</details>"
                for i, hint in enumerate(task["hints"], 1)
            )
        ),
        md(
            """
## Reference-решение

Код ниже — проверенный reference-скрипт. Он специально вынесен в отдельную
ячейку: сначала попробуйте сами, потом запустите и сравните подход.
"""
        ),
        code(strip_script(task["solution"])),
        md("### Запуск\n\nВыполните ячейку ниже, чтобы получить метрики и проверки `assert`."),
        code(
            """
# Запуск reference-решения
main()
"""
        ),
    ]

    if artifact_plots:
        cells.append(md("### Графики\n\nРешение сохранило графики в `artifacts/`."))
        cells.append(
            code(
                f"""
from IPython.display import Image, display

for path in sorted((ROOT / "artifacts").glob("{prefix}*.png")):
    print(path.name)
    display(Image(filename=str(path)))
"""
            )
        )

    cells.extend(
        [
            md(
                "## Критерии приёмки\n\n"
                + "\n".join(f"- [ ] {item}" for item in task["acceptance"])
            ),
            md(
                f"""
---

**Файл решения:** `{task['solution_file']}`  
**Проверка:** `.venv/bin/python verify.py --only {task['module']}`

Следующая задача: [{TASKS[index + 1]['id'].upper()} — {TASKS[index + 1]['title']}]({notebook_name(TASKS[index + 1])})
"""
                if index + 1 < len(TASKS)
                else f"""
---

**Файл решения:** `{task['solution_file']}`  
**Проверка:** `.venv/bin/python verify.py --only {task['module']}`

Это последняя задача курса.
"""
            ),
        ]
    )

    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = KERNEL
    notebook.metadata["language_info"] = LANGUAGE_INFO
    return notebook


def build_index() -> nbf.NotebookNode:
    rows = []
    for module in MODULES:
        rows.append(f"### M{module['number']}. {module['title']}\n")
        rows.append("| ID | Уровень | Задача | Ноутбук |")
        rows.append("|---|---|---|---|")
        for task in module_tasks(module["id"]):
            rows.append(
                f"| {task['id']} | {LEVELS[task['level']]} | {task['title']} | "
                f"[открыть]({notebook_name(task)}) |"
            )
        rows.append("")

    count = len(TASKS)
    cells = [
        md(
            f"""
# Classical ML Lab — ноутбуки по задачам

{count} ноутбуков: по одному на задачу. В каждом есть теория, условие, данные,
пустая ячейка для своей попытки, подсказки, reference-решение и критерии.

## Как работать

1. Запустите JupyterLab: `bash notebooks/run.sh` или desktop-файл
   `Classical ML Lab - Jupyter.bat`.
2. Откройте нужный ноутбук из таблицы ниже.
3. Выберите ядро **Python (learning_ml)**.
4. Выполните ячейки сверху вниз, но reference-решение запускайте только
   после своей попытки.
5. Сравните метрики с критериями приёмки.

> Если JupyterLab уже запущен на другом порту, откройте его и выберите
> эту папку как рабочую.
"""
        ),
        md("\n".join(rows)),
        md(
            """
## Полезные команды

```bash
# один ноутбук в терминале, без Jupyter
.venv/bin/python solutions/m1_t01_accuracy_trap.py

# все решения модуля
.venv/bin/python verify.py --only m1

# пересобрать ноутбуки после правок контента
.venv/bin/python notebooks/make_notebooks.py
```
"""
        ),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = KERNEL
    notebook.metadata["language_info"] = LANGUAGE_INFO
    return notebook


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    for index, task in enumerate(TASKS):
        path = NOTEBOOKS / notebook_name(task)
        nbf.write(build_task_notebook(task, index), path)
        print("written", path.name)

    index_path = NOTEBOOKS / "00_index.ipynb"
    nbf.write(build_index(), index_path)
    print("written", index_path.name)
    print(f"\nВсего: {len(TASKS)} ноутбуков + индекс")


if __name__ == "__main__":
    main()
