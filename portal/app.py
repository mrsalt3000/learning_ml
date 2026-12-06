"""Classical ML Lab — локальный учебный портал в стиле hadoop-lab/SQL lab."""

from __future__ import annotations

import html as html_lib
import os
import re
import socket
import sqlite3
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from content.base import LEVELS
from content.tasks import MODULES, TASKS, TASK_BY_ID, module_tasks, public_tasks
from portal.datasets import DATASETS, dataset_card
from portal.game import LIFECYCLE_STAGES
from portal.glossary import GLOSSARY

APP_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("PORTAL_DB", APP_DIR / "portal.db"))
JUPYTER_PORT = int(os.getenv("ML_JUPYTER_PORT", "8890"))
JUPYTER_URL = f"http://127.0.0.1:{JUPYTER_PORT}"

MODULE_BY_ID = {module["id"]: module for module in MODULES}
MODULE_LABELS = {module["id"]: f"M{module['number']}. {module['title']}" for module in MODULES}
MODULE_SHORT = {module["id"]: f"M{module['number']}" for module in MODULES}
DATASET_ANCHOR = {dataset["file"]: dataset["id"] for dataset in DATASETS}
TASK_INDEX = {task["id"]: index for index, task in enumerate(TASKS)}


class SolvedPayload(BaseModel):
    solved: bool


def jupyter_is_running() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", JUPYTER_PORT), timeout=0.4):
            return True
    except OSError:
        return False


def db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with db() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS progress (
                task_id TEXT PRIMARY KEY,
                solved INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """
        )


def solved_ids() -> set[str]:
    with db() as connection:
        rows = connection.execute(
            "SELECT task_id FROM progress WHERE solved = 1"
        ).fetchall()
    return {row["task_id"] for row in rows}


def set_solved(task_id: str, solved: bool) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db() as connection:
        connection.execute(
            """
            INSERT INTO progress(task_id, solved, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                solved = excluded.solved,
                updated_at = excluded.updated_at
            """,
            (task_id, 1 if solved else 0, now),
        )


def progress() -> dict:
    solved = solved_ids()
    by_module = {}
    for module in MODULES:
        tasks = module_tasks(module["id"])
        by_module[module["id"]] = {
            "solved": sum(1 for task in tasks if task["id"] in solved),
            "total": len(tasks),
        }
    return {
        "solved": len(solved),
        "total": len(TASKS),
        "by_module": by_module,
        "solved_ids": solved,
        "percent": round(len(solved) / len(TASKS) * 100) if TASKS else 0,
    }


def plain_text(value: str, limit: int = 170) -> str:
    text = re.sub(r"<[^>]+>", " ", value)
    text = html_lib.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "…"


def inline_code(value: str) -> Markup:
    escaped = str(escape(html_lib.unescape(value)))
    return Markup(re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped))


def task_notebook_name(task: dict) -> str:
    return Path(task["solution_file"]).stem + ".ipynb"


def task_card(task: dict, solved: set[str]) -> dict:
    return {
        "id": task["id"],
        "module": task["module"],
        "level": task["level"],
        "level_label": task["level_label"],
        "title": task["title"],
        "tags": task["tags"],
        "datasets": task["datasets"],
        "summary": plain_text(task["condition"]),
        "solved": task["id"] in solved,
        "search": " ".join(
            [task["id"], task["title"], *task["tags"], *task["datasets"]]
        ).lower(),
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Classical ML Lab", docs_url=None, redoc_url=None, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))
templates.env.filters["inline_code"] = inline_code
templates.env.filters["plain"] = plain_text
templates.env.globals.update(
    LEVELS=LEVELS,
    MODULE_BY_ID=MODULE_BY_ID,
    MODULE_LABELS=MODULE_LABELS,
    MODULE_SHORT=MODULE_SHORT,
    DATASET_ANCHOR=DATASET_ANCHOR,
    GLOSSARY_PAYLOAD=GLOSSARY,
)


@app.get("/api/health")
def api_health():
    current = progress()
    return {
        "ok": True,
        "service": "classical-ml-lab",
        "solved": current["solved"],
        "total": current["total"],
    }


@app.get("/api/progress")
def api_progress():
    current = progress()
    return {
        "solved": current["solved"],
        "total": current["total"],
        "by_module": current["by_module"],
    }


@app.post("/api/tasks/{task_id}/solved")
def api_set_solved(task_id: str, payload: SolvedPayload):
    if task_id not in TASK_BY_ID:
        raise HTTPException(404, "Задача не найдена")
    set_solved(task_id, payload.solved)
    return {"ok": True, "task_id": task_id, "solved": payload.solved}


@app.get("/")
def index(request: Request):
    current = progress()
    modules = [
        {
            **module,
            "solved": current["by_module"][module["id"]]["solved"],
            "total": current["by_module"][module["id"]]["total"],
            "percent": round(
                current["by_module"][module["id"]]["solved"]
                / current["by_module"][module["id"]]["total"]
                * 100
            ),
        }
        for module in MODULES
    ]
    cards = [
        {
            **meta,
            "task_ids": [task["id"] for task in TASKS if meta["file"] in task["datasets"]],
        }
        for meta in DATASETS
    ]
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "active": "index",
            "stats": current,
            "modules": modules,
            "datasets": cards,
        },
    )


@app.get("/tasks")
def tasks_page(request: Request):
    current = progress()
    cards = [task_card(task, current["solved_ids"]) for task in public_tasks()]
    module_counts = {
        module["id"]: len(module_tasks(module["id"])) for module in MODULES
    }
    level_counts = {
        level: sum(1 for task in TASKS if task["level"] == level) for level in LEVELS
    }
    preset_module = request.query_params.get("module")
    preset_level = request.query_params.get("level")
    if preset_module not in MODULE_BY_ID:
        preset_module = "all"
    if preset_level not in LEVELS:
        preset_level = "all"
    return templates.TemplateResponse(
        request=request,
        name="tasks.html",
        context={
            "active": "tasks",
            "stats": current,
            "tasks": cards,
            "modules": MODULES,
            "module_counts": module_counts,
            "level_counts": level_counts,
            "preset_module": preset_module,
            "preset_level": preset_level,
        },
    )


@app.get("/tasks/{task_id}")
def task_page(request: Request, task_id: str):
    task = TASK_BY_ID.get(task_id)
    if task is None:
        raise HTTPException(404, "Задача не найдена")
    current = progress()
    index = TASK_INDEX[task_id]
    previous = TASKS[index - 1] if index > 0 else None
    following = TASKS[index + 1] if index + 1 < len(TASKS) else None
    module = MODULE_BY_ID[task["module"]]
    return templates.TemplateResponse(
        request=request,
        name="task.html",
        context={
            "active": "tasks",
            "stats": current,
            "task": task,
            "module": module,
            "solved": task_id in current["solved_ids"],
            "previous": previous,
            "following": following,
        },
    )


@app.get("/theory")
def theory_page(request: Request):
    current = progress()
    modules = [
        {
            **module,
            "solved": current["by_module"][module["id"]]["solved"],
            "total": current["by_module"][module["id"]]["total"],
            "summary": plain_text(module["theory"], 180),
        }
        for module in MODULES
    ]
    return templates.TemplateResponse(
        request=request,
        name="theory.html",
        context={"active": "theory", "stats": current, "modules": modules},
    )


@app.get("/theory/{module_id}")
def theory_detail(request: Request, module_id: str):
    module = MODULE_BY_ID.get(module_id)
    if module is None:
        raise HTTPException(404, "Модуль не найден")
    current = progress()
    tasks = [task_card(task, current["solved_ids"]) for task in module_tasks(module_id)]
    return templates.TemplateResponse(
        request=request,
        name="theory_page.html",
        context={
            "active": "theory",
            "stats": current,
            "module": module,
            "tasks": tasks,
        },
    )


@app.get("/solutions")
def solutions_page(request: Request):
    current = progress()
    groups = []
    for module in MODULES:
        tasks = [
            {
                **task,
                "solved": task["id"] in current["solved_ids"],
            }
            for task in TASKS
            if task["module"] == module["id"]
        ]
        groups.append({**module, "tasks": tasks})
    return templates.TemplateResponse(
        request=request,
        name="solutions.html",
        context={"active": "solutions", "stats": current, "groups": groups},
    )


@app.get("/datasets")
def datasets_page(request: Request):
    cards = []
    for meta in DATASETS:
        card = dataset_card(meta)
        card["task_ids"] = [
            task["id"] for task in TASKS if meta["file"] in task["datasets"]
        ]
        cards.append(card)
    return templates.TemplateResponse(
        request=request,
        name="datasets.html",
        context={"active": "datasets", "stats": progress(), "datasets": cards},
    )



@app.get("/jupyter")
def jupyter_entry(request: Request):
    if jupyter_is_running():
        return RedirectResponse(
            f"{JUPYTER_URL}/lab/tree/notebooks/00_index.ipynb",
            status_code=307,
        )
    return templates.TemplateResponse(
        request=request,
        name="jupyter.html",
        context={
            "active": "jupyter",
            "stats": progress(),
            "jupyter_url": JUPYTER_URL,
            "jupyter_port": JUPYTER_PORT,
        },
    )



@app.get("/lifecycle")
def lifecycle_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="lifecycle_game.html",
        context={
            "active": "lifecycle",
            "stats": progress(),
            "stages": LIFECYCLE_STAGES,
        },
    )



@app.get("/glossary")
def glossary_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="glossary.html",
        context={"active": "glossary", "stats": progress(), "glossary": GLOSSARY},
    )



@app.get("/jupyter/{task_id}")
def jupyter_task(request: Request, task_id: str):
    task = TASK_BY_ID.get(task_id)
    if task is None:
        raise HTTPException(404, "Задача не найдена")
    notebook_name = task_notebook_name(task)
    if jupyter_is_running():
        return RedirectResponse(
            f"{JUPYTER_URL}/lab/tree/notebooks/{notebook_name}",
            status_code=307,
        )
    return templates.TemplateResponse(
        request=request,
        name="jupyter.html",
        context={
            "active": "jupyter",
            "stats": progress(),
            "jupyter_url": JUPYTER_URL,
            "jupyter_port": JUPYTER_PORT,
            "task": task,
            "notebook_name": notebook_name,
        },
    )


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)
