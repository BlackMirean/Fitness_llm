#!/bin/bash
set -x
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=python3

# is the negative rerank result caused by the original recipe's frozen backbone?
$PY src/train_ce.py --backbone bert-base-uncased --negatives eval/ce_negatives.jsonl \
    --unfreeze full --epochs 3 --seed 20250804 --out models/ce_full_s20250804 || exit 1

# wait for the main retrieval eval to finish before competing for the GPU
while pgrep -f "eval_retrieval.py" > /dev/null; do sleep 20; done

$PY src/eval_retrieval.py \
  --dssm_dirs models/dssm_infonce_s20250804 \
  --ce_dirs models/ce_full_s20250804 \
  --out results/stage3_ce_fullunfreeze.json || exit 1

$PY src/diagnose.py \
  --dssm_dirs models/dssm_orig_pairwise models/dssm_bertbase_infonce models/dssm_infonce_s20250804 \
  --ce_dirs models/ce_layer11_s20250804 models/ce_full_s20250804 || exit 1
echo "FOLLOWUP_DONE"
