"""Публичный API контент-пакета."""

from .base import LEVELS, solution
from .m1 import TASKS_M1
from .m2 import TASKS_M2
from .m3 import TASKS_M3
from .m4 import TASKS_M4
from .m5 import TASKS_M5
from .modules import MODULES
from .tasks import TASK_BY_ID, TASKS, module_tasks, public_tasks, validate

__all__ = [
    "LEVELS",
    "MODULES",
    "TASKS",
    "TASK_BY_ID",
    "TASKS_M1",
    "TASKS_M2",
    "TASKS_M3",
    "TASKS_M4",
    "TASKS_M5",
    "module_tasks",
    "public_tasks",
    "solution",
    "validate",
]
