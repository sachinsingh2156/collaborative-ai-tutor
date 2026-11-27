#!/usr/bin/env bash
# Exp 1–3 main pipeline: serve workload with all systems, then judge
# (primary judge + secondary judge subset).
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

"$PYTHON" experiments/run_workload.py
"$PYTHON" experiments/judge.py --judge gemma3:12b
"$PYTHON" experiments/judge.py --judge llama3.1:8b --subset 40 \
  --systems F-MALF,B1-Single-L,B1-Single-S,B2-MAS-L
