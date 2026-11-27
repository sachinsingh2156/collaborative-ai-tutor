#!/usr/bin/env bash
# Resume: finish judging, secondary-judge subset, Exp 4, Exp 5, analysis.
# Unloads Ollama models between stages to free Metal memory.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

unload() {
  if ! command -v ollama >/dev/null 2>&1; then
    return 0
  fi
  local models
  models="$(ollama ps 2>/dev/null | awk 'NR>1{print $1}' || true)"
  for m in $models; do
    ollama stop "$m" || true
  done
}

"$PYTHON" experiments/judge.py --judge gemma3:12b
unload
"$PYTHON" experiments/judge.py --judge llama3.1:8b --subset 40 \
  --systems F-MALF,B1-Single-L,B1-Single-S,B2-MAS-L
unload
"$PYTHON" experiments/exp4_personalization.py | tee results/exp4.log
unload
"$PYTHON" experiments/exp5_scalability.py | tee results/exp5.log
unload
"$PYTHON" experiments/analyze.py | tee results/analysis.txt
echo "ALL DONE"
