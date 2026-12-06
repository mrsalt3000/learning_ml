"""Базовые структуры контента: уровни, модули и загрузка решений."""

from __future__ import annotations

from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOLUTIONS = ROOT / "solutions"

LEVELS = {
    "basic": "базовая",
    "medium": "средняя",
    "hard": "сложная",
}


def solution(name: str) -> str:
    path = SOLUTIONS / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"Нет reference-решения: {path}")
    return path.read_text(encoding="utf-8")


def task(
    *,
    task_id: str,
    module: str,
    level: str,
    title: str,
    tags: list[str],
    datasets: list[str],
    theory: str,
    condition: str,
    hints: list[str],
    acceptance: list[str],
    solution_name: str,
) -> dict[str, Any]:
    if level not in LEVELS:
        raise ValueError(f"Неизвестный уровень: {level}")
    return {
        "id": task_id,
        "module": module,
        "level": level,
        "level_label": LEVELS[level],
        "title": title,
        "tags": tags,
        "datasets": datasets,
        "theory": theory.strip(),
        "condition": condition.strip(),
        "hints": hints,
        "acceptance": acceptance,
        "solution": solution(solution_name),
        "solution_file": f"solutions/{solution_name}.py",
    }
