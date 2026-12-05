#!/usr/bin/env bash
# Round 2b: same-day timing controls, run after run_round2.sh has finished (no concurrent load).
set -euo pipefail
cd "$(dirname "$0")/.."
export OLLAMA_HOST=http://localhost:11434
PY=.venv/bin/python
until grep -aq "ROUND2 DONE" results/round2/run.log; do sleep 30; done
unload() { for m in $(ollama ps 2>/dev/null | awk 'NR>1{print $1}'); do ollama stop "$m" || true; done; }
unload
$PY experiments/run_workload.py --systems F-MALF-rerun2,B1-Single-L-rerun,B1-Single-S-rerun,B2-MAS-L-rerun,F-MALF-allAgents-rerun,F-MALF-allAgents-noCap-rerun,F-MALF-verify-rerun,F-MALF-escalate-rerun
unload
echo "ROUND2B DONE"
