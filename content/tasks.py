"""Сборка каталога задач и валидация контент-пакета."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import LEVELS, ROOT
from .m1 import TASKS_M1
from .m2 import TASKS_M2
from .m3 import TASKS_M3
from .m4 import TASKS_M4
from .m5 import TASKS_M5
from .modules import MODULES

TASKS: list[dict[str, Any]] = TASKS_M1 + TASKS_M2 + TASKS_M3 + TASKS_M4 + TASKS_M5
TASK_BY_ID = {task["id"]: task for task in TASKS}
MODULE_BY_ID = {module["id"]: module for module in MODULES}


def module_tasks(module_id: str) -> list[dict[str, Any]]:
    return [task for task in TASKS if task["module"] == module_id]


def public_tasks() -> list[dict[str, Any]]:
    """Задачи для отдачи во фронтенд: без reference-решения."""
    private = {"solution", "solution_file"}
    return [
        {key: value for key, value in task.items() if key not in private}
        for task in TASKS
    ]


def validate() -> dict[str, Any]:
    errors: list[str] = []
    ids = [task["id"] for task in TASKS]
    if len(ids) != len(set(ids)):
        errors.append("Дубли task.id")
    if len(TASKS) != 30:
        errors.append(f"Ожидалось 30 задач, получено {len(TASKS)}")

    datasets_dir = ROOT / "datasets"
    for module in MODULES:
        expected = module["tasks"]
        actual = [task["id"] for task in module_tasks(module["id"])]
        if actual != expected:
            errors.append(f"{module['id']}: порядок задач {actual} != {expected}")

    for task in TASKS:
        prefix = task["id"]
        if task["module"] not in MODULE_BY_ID:
            errors.append(f"{prefix}: неизвестный module {task['module']}")
        if task["level"] not in LEVELS:
            errors.append(f"{prefix}: неизвестный level {task['level']}")
        if not task["theory"].strip():
            errors.append(f"{prefix}: пустая theory")
        if not task["condition"].strip():
            errors.append(f"{prefix}: пустое condition")
        if len(task["hints"]) < 2:
            errors.append(f"{prefix}: меньше двух подсказок")
        if not task["acceptance"]:
            errors.append(f"{prefix}: нет acceptance")
        if not task["solution"].strip():
            errors.append(f"{prefix}: пустое solution")
        for dataset in task["datasets"]:
            if not (datasets_dir / dataset).exists():
                errors.append(f"{prefix}: нет датасета {dataset}")

    per_module = {
        module["id"]: {
            level: sum(
                1
                for task in module_tasks(module["id"])
                if task["level"] == level
            )
            for level in LEVELS
        }
        for module in MODULES
    }
    for module_id, counts in per_module.items():
        if counts != {"basic": 2, "medium": 2, "hard": 2}:
            errors.append(f"{module_id}: уровни {counts}, ожидалось 2/2/2")

    return {
        "ok": not errors,
        "errors": errors,
        "tasks": len(TASKS),
        "modules": len(MODULES),
        "per_module": per_module,
    }


if __name__ == "__main__":
    report = validate()
    print(report)
    raise SystemExit(0 if report["ok"] else 1)
