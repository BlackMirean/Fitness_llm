#!/bin/bash
set -x
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 src/gen_plans.py --arms A,B,C,D \
  --seeds 20250804,20250805,20250806 --n_profiles 60 --workers 8 \
  --out results/plans_raw.jsonl
echo "PLANS_DONE"
