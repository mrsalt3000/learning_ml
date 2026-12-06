"""Прогон всех reference-решений и проверка контента.

Запуск из корня проекта:
    .venv/bin/python verify.py
    .venv/bin/python verify.py --only m1
    .venv/bin/python verify.py --jobs 1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from content.tasks import validate

ROOT = Path(__file__).resolve().parent
SOLUTIONS = ROOT / "solutions"


def run_one(path: Path, timeout: int) -> tuple[Path, float, int, str, str]:
    started = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, path.name],
            cwd=SOLUTIONS,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return path, time.perf_counter() - started, result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as exc:
        return path, time.perf_counter() - started, -1, exc.stdout or "", f"timeout {timeout}s"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="префикс модуля: m1, m2, m3, m4")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    report = validate()
    if not report["ok"]:
        print("Контент невалиден:")
        for error in report["errors"]:
            print("  -", error)
        raise SystemExit(1)

    files = sorted(SOLUTIONS.glob("m*_t*.py"))
    if args.only:
        files = [path for path in files if path.name.startswith(args.only + "_")]
    if not files:
        raise SystemExit(f"Нет решений для фильтра {args.only!r}")

    print(f"Проверяю {len(files)} решений (timeout={args.timeout}s, jobs={args.jobs})\n")
    failures = []
    total_started = time.perf_counter()

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(run_one, path, args.timeout): path for path in files}
        for future in as_completed(futures):
            path, elapsed, code, stdout, stderr = future.result()
            if code == 0:
                print(f"PASS  {path.name:38} {elapsed:6.1f}s")
            else:
                failures.append((path.name, stdout, stderr))
                print(f"FAIL  {path.name:38} {elapsed:6.1f}s")

    total = time.perf_counter() - total_started
    print(f"\nИтого: {len(files) - len(failures)}/{len(files)} PASS за {total:.1f}s")
    if failures:
        print("\n--- Детали падений ---")
        for name, stdout, stderr in failures:
            print(f"\n### {name}")
            if stdout:
                print(stdout[-4000:])
            if stderr:
                print(stderr[-4000:])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
