#!/bin/bash
set -x
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=python3

# poll until the stage 5/6 generation is gone, so stage 9 never shares Ollama slots with it
while pgrep -f 'gen_pl''ans.py' > /dev/null; do sleep 30; done
echo "GEN_PLANS_FINISHED"
sleep 10

# concurrency 1 + exponential backoff inside the script
$PY src/stage9_routing.py --workers 1 || echo "STAGE9_FAILED"
$PY src/eval_plans.py || echo "EVALPLANS_FAILED"
$PY src/failure_injection.py || echo "INJECTION_FAILED"
$PY src/make_figures.py || echo "FIGURES_FAILED"
$PY src/make_report.py  || echo "REPORT_FAILED"
echo "FINISH_ALL_DONE"
