#!/bin/bash
set -x
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=python3
$PY src/train_dssm.py --backbone bert-base-uncased --objective pairwise \
    --unfreeze pooler_only --pooling pooler --seed 20250804 \
    --out models/dssm_orig_pairwise || exit 1
$PY src/train_dssm.py --backbone bert-base-uncased --objective infonce \
    --unfreeze full --pooling pooler --seed 20250804 \
    --out models/dssm_bertbase_infonce || exit 1
for S in 20250804 20250805 20250806; do
  $PY src/train_ce.py --backbone bert-base-uncased --negatives eval/ce_negatives.jsonl \
      --unfreeze layer11 --seed $S --out models/ce_layer11_s$S || exit 1
done
echo "STAGE2_TRAIN_DONE"
