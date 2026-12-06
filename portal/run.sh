#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/work/learning_ml
mkdir -p logs
exec .venv/bin/python -m uvicorn portal.app:app \
  --host 127.0.0.1 \
  --port "${ML_LAB_PORT:-8091}" \
  >> logs/portal.log 2>&1
