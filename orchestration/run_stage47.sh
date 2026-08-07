#!/bin/bash
set -x
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=python3
while pgrep -f "diagnose.py" > /dev/null; do sleep 15; done
$PY src/stage4_failures.py --ce_dir models/ce_full_s20250804 --qset synthetic --n_sample 50
$PY src/stage4_failures.py --ce_dir models/ce_full_s20250804 --qset handwritten --n_sample 50
$PY src/stage7.py --dssm_dir models/dssm_infonce_s20250804
echo "STAGE47_DONE"
