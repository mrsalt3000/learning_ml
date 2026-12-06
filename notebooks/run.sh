#!/usr/bin/env bash
set -euo pipefail
cd /mnt/c/work/learning_ml
mkdir -p logs
exec .venv/bin/jupyter lab \
  --no-browser \
  --ip=127.0.0.1 \
  --port="${ML_JUPYTER_PORT:-8890}" \
  --ServerApp.root_dir=/mnt/c/work/learning_ml \
  --ServerApp.token='' \
  --ServerApp.password='' \
  >> logs/jupyter.log 2>&1
