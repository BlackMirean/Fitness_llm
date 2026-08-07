#!/bin/bash
# Stage 2 training driver: hard-negative mining + DSSM (3 seeds x 2 objectives) + CE (3 seeds)
set -x
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=python3

$PY src/mine_negatives.py --dense sentence-transformers/all-MiniLM-L6-v2 --depth 50 --n_neg 8 \
    --out eval/ce_negatives.jsonl || exit 1

for S in 20250804 20250805 20250806; do
  # modernised: InfoNCE in-batch negatives, full unfreeze, mean pooling, MiniLM backbone
  $PY src/train_dssm.py --backbone sentence-transformers/all-MiniLM-L6-v2 \
      --objective infonce --unfreeze full --pooling mean --seed $S \
      --out models/dssm_infonce_s$S || exit 1
done

# faithful replication of the original recipe (pairwise BCE, pooler-only, bert-base) - seed 0 only
$PY src/train_dssm.py --backbone bert-base-uncased --objective pairwise \
    --unfreeze pooler_only --pooling pooler --seed 20250804 \
    --out models/dssm_orig_pairwise || exit 1
# same original architecture but full unfreeze, to separate "objective" from "what is trainable"
$PY src/train_dssm.py --backbone bert-base-uncased --objective infonce \
    --unfreeze full --pooling pooler --seed 20250804 \
    --out models/dssm_bertbase_infonce || exit 1

for S in 20250804 20250805 20250806; do
  $PY src/train_ce.py --backbone bert-base-uncased --negatives eval/ce_negatives.jsonl \
      --unfreeze layer11 --seed $S --out models/ce_layer11_s$S || exit 1
done
echo "STAGE2_TRAIN_DONE"
