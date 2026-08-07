#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# One-command reproduction of the whole evaluation suite.
#
#   bash run_all.sh              full run (stage 0 re-downloads the corpus)
#   SKIP_CORPUS=1 bash run_all.sh   reuse corpus/ and eval/ already on disk
#
# Every stage writes its own JSON to results/ as soon as it finishes, so a
# killed run loses at most the stage it was in.  Long stages are safe to re-run:
# stage 5/6 resumes from results/plans_raw.jsonl.
# ---------------------------------------------------------------------------
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PY="${PY:-python3}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
mkdir -p logs results/figures models

SEEDS="20250804,20250805,20250806"
S1=20250804; S2=20250805; S3=20250806
DSSM_MAIN=models/dssm_infonce_s$S1
CE_MAIN=models/ce_full_s$S1

step () { echo; echo "=============== $* ==============="; }

# ---------------------------------------------------------------- stage 0/1
if [ "${SKIP_CORPUS:-0}" != "1" ]; then
  step "stage 0: build corpus (wger + USDA FoodData Central + Europe PMC)"
  $PY src/build_corpus.py 2>&1 | tee logs/00_build_corpus.log

  step "stage 1: synthetic doc2query eval set + LLM audit (needs Ollama running)"
  $PY src/gen_queries.py 2>&1 | tee logs/01_gen_queries.log

  step "stage 1b: hand-written set -- pool candidates, LLM-rank, then adjudicate"
  $PY src/annotate_pool.py 2>&1 | tee logs/01b_pool.log
  $PY src/annotate_shortlist.py 2>&1 | tee -a logs/01b_pool.log
  echo "  >> adjudicate eval/handwritten_shortlist.txt into"
  echo "  >> eval/handwritten_gold_adjudicated.json, then rerun this script"
fi
$PY src/make_handwritten_test.py 2>&1 | tee logs/01c_handwritten.log

# ---------------------------------------------------------------- stage 2 train
step "stage 2a: mine hard negatives for the cross-encoder (train split only)"
$PY src/mine_negatives.py --dense sentence-transformers/all-MiniLM-L6-v2 \
    --depth 50 --n_neg 8 --out eval/ce_negatives.jsonl 2>&1 | tee logs/02a_mine.log

step "stage 2b: train DSSM two-tower -- 3 seeds of the modernised recipe"
for S in $S1 $S2 $S3; do
  $PY src/train_dssm.py --backbone sentence-transformers/all-MiniLM-L6-v2 \
      --objective infonce --unfreeze full --pooling mean --seed "$S" \
      --out models/dssm_infonce_s$S
done 2>&1 | tee logs/02b_dssm.log

step "stage 2c: DSSM ablation -- faithful replication of the original recipe"
# original train_recall_model.py: BertModel pooler output, cosine/0.05, sigmoid+BCE
# against randomly sampled negatives, only pooler.dense trainable
$PY src/train_dssm.py --backbone bert-base-uncased --objective pairwise \
    --unfreeze pooler_only --pooling pooler --seed $S1 \
    --out models/dssm_orig_pairwise 2>&1 | tee logs/02c_dssm_orig.log
# same backbone + pooling, but modern objective: isolates "objective" from "backbone"
$PY src/train_dssm.py --backbone bert-base-uncased --objective infonce \
    --unfreeze full --pooling pooler --seed $S1 \
    --out models/dssm_bertbase_infonce 2>&1 | tee -a logs/02c_dssm_orig.log

step "stage 2d: train cross-encoder rerankers"
# original train_rank_model.py recipe: only layer 11 + pooler + classifier trainable
for S in $S1 $S2 $S3; do
  $PY src/train_ce.py --backbone bert-base-uncased --negatives eval/ce_negatives.jsonl \
      --unfreeze layer11 --seed "$S" --out models/ce_layer11_s$S
done 2>&1 | tee logs/02d_ce.log
# full unfreeze, to test whether the frozen backbone is what breaks reranking
$PY src/train_ce.py --backbone bert-base-uncased --negatives eval/ce_negatives.jsonl \
    --unfreeze full --seed $S1 --out $CE_MAIN 2>&1 | tee -a logs/02d_ce.log

# ---------------------------------------------------------------- stage 2/3 eval
step "stage 2+3: retrieval ablation, rerank gain curve, latency"
$PY src/eval_retrieval.py \
  --dssm_dirs models/dssm_infonce_s$S1 models/dssm_infonce_s$S2 models/dssm_infonce_s$S3 \
              models/dssm_orig_pairwise models/dssm_bertbase_infonce \
  --ce_dirs models/ce_layer11_s$S1 models/ce_layer11_s$S2 models/ce_layer11_s$S3 \
  --out results/stage2_retrieval.json 2>&1 | tee logs/03_eval_retrieval.log

$PY src/eval_retrieval.py --dssm_dirs $DSSM_MAIN --ce_dirs $CE_MAIN \
  --out results/stage3_ce_fullunfreeze.json 2>&1 | tee logs/03b_ce_full.log

step "diagnostics: representation collapse + reranker discrimination"
$PY src/diagnose.py \
  --dssm_dirs models/dssm_orig_pairwise models/dssm_bertbase_infonce $DSSM_MAIN \
  --ce_dirs models/ce_layer11_s$S1 $CE_MAIN 2>&1 | tee logs/03c_diagnose.log

# ---------------------------------------------------------------- stage 4
step "stage 4: failure-mode taxonomy over queries the reranked pipeline still misses"
$PY src/stage4_failures.py --ce_dir $CE_MAIN --qset synthetic   --n_sample 50 \
    2>&1 | tee logs/04_failures.log
$PY src/stage4_failures.py --ce_dir $CE_MAIN --qset handwritten --n_sample 50 \
    2>&1 | tee -a logs/04_failures.log

# ---------------------------------------------------------------- stage 5/6
step "stage 5+6: structured plan generation, 4 arms x 3 seeds x 60 profiles (LONG)"
# resumable: re-running skips (arm, seed, profile) triples already in the jsonl
$PY src/gen_plans.py --arms A,B,C,D --seeds "$SEEDS" --n_profiles 60 --workers 8 \
    --out results/plans_raw.jsonl 2>&1 | tee logs/05_plans.log
$PY src/eval_plans.py 2>&1 | tee logs/05b_eval_plans.log

# ---------------------------------------------------------------- stage 7
step "stage 7: chunk grid + metadata pre-filtering"
$PY src/stage7.py --dssm_dir $DSSM_MAIN 2>&1 | tee logs/06_stage7.log

# ---------------------------------------------------------------- stage 8
step "stage 9: intent routing -- rules vs model vs model+rule fallback"
# concurrency 1 on purpose: this shares one Ollama server with stage 5/6
$PY src/stage9_routing.py --workers 1 2>&1 | tee logs/09_routing.log

step "stage 8: failure-injection tests of the degradation paths"
$PY src/failure_injection.py 2>&1 | tee logs/07_injection.log

step "figures + RESULTS.md"
$PY src/make_figures.py 2>&1 | tee logs/08_figures.log
$PY src/make_report.py  2>&1 | tee -a logs/08_figures.log

echo
echo "ALL DONE -> results/*.json  results/figures/*.png  RESULTS.md"
