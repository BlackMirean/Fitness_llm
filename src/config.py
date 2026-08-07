"""Global configuration + seeding for the fitness-RAG evaluation suite.

Every number reported in RESULTS.md is produced by scripts that import this
module, so that the random state is identical across reruns.
"""
import os
import random
import json

import numpy as np

SEED = 20250804
SEEDS = [20250804, 20250805, 20250806]  # multi-seed runs (training / generation)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(ROOT, "corpus")
EVAL_DIR = os.path.join(ROOT, "eval")
RESULTS_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
MODEL_DIR = os.path.join(ROOT, "models")
LOG_DIR = os.path.join(ROOT, "logs")
for _d in (CORPUS_DIR, EVAL_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- chunking
# Default chunk policy (ablated in stage 7.1).
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
CHUNK_GRID_SIZES = [500, 900, 1500]
CHUNK_GRID_OVERLAPS = [0, 150]

# ---------------------------------------------------------------- models
# English corpus -> English backbones. See RESULTS.md "Language decision".
BERT_BASE = "bert-base-uncased"          # original author's backbone family
MINILM = "sentence-transformers/all-MiniLM-L6-v2"   # zero-shot dense baseline
BGE_SMALL = "BAAI/bge-small-en-v1.5"     # second zero-shot dense baseline

# DSSM (stage 2)
DSSM_TEMP = 0.05        # same temperature as the original train_recall_model.py
DSSM_EPOCHS = 6
DSSM_BATCH = 64
DSSM_LR = 2e-5
DSSM_MAXLEN = 256

# Cross-encoder (stage 2)
CE_EPOCHS = 3
CE_BATCH = 32
CE_LR = 2e-5
CE_MAXLEN = 256
CE_NEG_PER_POS = 4

# ---------------------------------------------------------------- eval
K_LIST = [1, 5, 10, 50]
RERANK_K_GRID = [10, 20, 50, 100]
BOOTSTRAP_N = 1000
CANDIDATE_POOL = 100      # first-stage depth handed to the reranker/metrics

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "qwen2.5-14b-instruct-q4km:latest"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    print(f"[write] {path}")


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[write] {path}  ({len(rows)} rows)")


def config_snapshot():
    return {
        "seed": SEED, "seeds": SEEDS,
        "chunk_chars": CHUNK_CHARS, "chunk_overlap": CHUNK_OVERLAP,
        "bert_base": BERT_BASE, "minilm": MINILM, "bge_small": BGE_SMALL,
        "dssm": {"temp": DSSM_TEMP, "epochs": DSSM_EPOCHS, "batch": DSSM_BATCH,
                 "lr": DSSM_LR, "maxlen": DSSM_MAXLEN},
        "cross_encoder": {"epochs": CE_EPOCHS, "batch": CE_BATCH, "lr": CE_LR,
                          "maxlen": CE_MAXLEN, "neg_per_pos": CE_NEG_PER_POS},
        "k_list": K_LIST, "rerank_k_grid": RERANK_K_GRID,
        "bootstrap_n": BOOTSTRAP_N, "candidate_pool": CANDIDATE_POOL,
        "ollama_model": OLLAMA_MODEL,
    }
