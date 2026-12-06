"""Экспорт контент-пакета в JSON для встраивания в тренажёр.

Публичная версия не содержит reference-решений; полная — содержит.
"""

from __future__ import annotations

import json
from pathlib import Path

from content.tasks import MODULES, TASKS, public_tasks, validate

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
DIST.mkdir(exist_ok=True)


def main() -> None:
    report = validate()
    if not report["ok"]:
        raise SystemExit(f"Контент невалиден: {report['errors']}")

    public = {
        "version": 1,
        "language": "ru",
        "levels": {"basic": "базовая", "medium": "средняя", "hard": "сложная"},
        "modules": MODULES,
        "tasks": public_tasks(),
    }
    full = {
        "version": 1,
        "language": "ru",
        "levels": {"basic": "базовая", "medium": "средняя", "hard": "сложная"},
        "modules": MODULES,
        "tasks": TASKS,
    }

    (DIST / "tasks.json").write_text(
        json.dumps(public, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (DIST / "tasks_full.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"OK: {len(TASKS)} задач, {len(MODULES)} модулей")
    print(f"  {DIST / 'tasks.json'} (без решений)")
    print(f"  {DIST / 'tasks_full.json'} (с решениями)")


if __name__ == "__main__":
    main()
