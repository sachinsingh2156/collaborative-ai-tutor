#!/usr/bin/env bash
# Same-session timing for the remaining ablations (after rerun judging has finished), anchored by another F-MALF run.
set -euo pipefail
cd "$(dirname "$0")/.."
export OLLAMA_HOST=http://localhost:11434
while pgrep -f "judge" >/dev/null; do sleep 30; done
for m in $(ollama ps 2>/dev/null | awk 'NR>1{print $1}'); do ollama stop "$m" || true; done
.venv/bin/python experiments/run_workload.py --systems F-MALF-rerun3,F-MALF-noCache-rerun,F-MALF-noRAG-rerun,F-MALF-homog3B-rerun
echo "ROUND2D DONE"
