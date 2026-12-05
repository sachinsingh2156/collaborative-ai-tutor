#!/usr/bin/env bash
# Round 2 (supervisor comments): new tutor variants, primary judging, stress test, judge panel.
# See results/round2/PREREGISTRATION.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export OLLAMA_HOST=http://localhost:11434
PY=.venv/bin/python
NEW=F-MALF-rerun,F-MALF-allAgents-noCap,F-MALF-verify,F-MALF-escalate
PANEL=B1-Single-L,B2-MAS-L,B1-Single-S,F-MALF,F-MALF-allAgents,F-MALF-allAgents-noCap,F-MALF-verify,F-MALF-escalate
unload() { for m in $(ollama ps 2>/dev/null | awk 'NR>1{print $1}'); do ollama stop "$m" || true; done; }

unload
$PY experiments/run_workload.py --systems $NEW
unload
$PY experiments/judge.py --judge gemma3:12b --systems $NEW
$PY experiments/round2_stress.py --judge gemma3:12b
unload
$PY experiments/judge.py --judge llama3.1:8b --systems $PANEL --outdir results/round2/judged_panel
$PY experiments/round2_stress.py --judge llama3.1:8b
unload
$PY experiments/judge.py --judge phi4:latest --systems $PANEL --outdir results/round2/judged_panel
$PY experiments/round2_stress.py --judge phi4:latest
unload
echo "ROUND2 DONE"
