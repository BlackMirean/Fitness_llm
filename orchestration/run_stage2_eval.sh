#!/bin/bash
set -x
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 src/eval_retrieval.py \
  --dssm_dirs models/dssm_infonce_s20250804 models/dssm_infonce_s20250805 models/dssm_infonce_s20250806 \
              models/dssm_orig_pairwise models/dssm_bertbase_infonce \
  --ce_dirs models/ce_layer11_s20250804 models/ce_layer11_s20250805 models/ce_layer11_s20250806 \
  --out results/stage2_retrieval.json
echo "STAGE2_EVAL_DONE"
