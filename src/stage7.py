"""Stage 7 -- two cheap retrieval-side upgrades.

7.1  chunk length x overlap grid  (3 sizes x 2 overlaps = 6 index builds)
     PROBLEM: the gold label is a chunk id produced by the default policy, so it
     does not exist under a different policy.  SOLUTION: stage 7.1 is scored at
     PARENT-DOCUMENT level -- a hit is any retrieved chunk whose parent_id equals
     the gold chunk's parent_id.  Parent-level numbers are therefore NOT
     comparable to the chunk-level numbers in stage 2; they are only comparable
     to each other, within this table.

7.2  metadata pre-filtering
     Three conditions on the identical query set and identical retriever:
       none      search all 5,659 chunks
       rule      a keyword rule maps the query to a category subset, and only
                 those chunks are searchable (realistic: no gold information)
       oracle    restrict to the gold chunk's own category (upper bound only --
                 it uses the label, so it is NOT an achievable system)
     Reported: Recall@5, NDCG@10, and the candidate-pool reduction ratio.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from build_corpus import chunk_corpus
from retrieval import (BM25Retriever, DenseEncoder, DenseRetriever, aggregate,
                       per_query_metrics)

# ------------------------------------------------------------------ 7.2 rules
CATEGORY_RULES = [
    ("nutrition_facts", r"how (much|many) (protein|calorie|carb|fat|kcal|sugar|fibre|fiber)|"
                        r"calories in|protein in|per 100 ?g|nutrition facts|grams of"),
    ("injury_contraindication", r"\bhurt|\bpain|injur|sore(ness)?\b|ache|tendin|impinge|"
                                r"acl\b|rotator|sprain|strain\b|safe to (lift|train)"),
    ("nutrition", r"\bdiet|\beat|\bmeal|protein intake|creatine|supplement|caffeine|"
                  r"vitamin|fish oil|carb|hydrat|water|calorie (deficit|surplus)"),
    ("recovery", r"\bsleep|\brest\b|recover|foam roll|stretch|doms|overtrain|fatigue"),
    ("special_population", r"\bpregnan|\bage[d]? \d|older|elderly|teen|kid\b|child|"
                           r"diabet|blood pressure|hypertens|menopaus"),
    ("body_composition", r"body fat|lose (weight|fat)|fat loss|bmi\b|weight loss|"
                         r"body composition|lean mass"),
    ("training_programming", r"sets? per week|how many sets|volume|program|split|"
                             r"progress|rpe\b|failure|frequency|periodi|deload"),
    ("exercise_technique", r"how (do|to) i? ?do|form\b|technique|proper|which muscles|"
                           r"muscles? (does|work)|exercise for|best .* exercise"),
]


def rule_categories(q):
    ql = q.lower()
    hits = [c for c, pat in CATEGORY_RULES if re.search(pat, ql)]
    return hits or None          # None == no confident prediction -> no filter


def eval_parent_level(arm, queries, gold_parent, k_list=(1, 5, 10, 50), depth=100):
    pq = []
    res = arm.search_batch([q["query"] for q in queries], depth)
    for q, cands in zip(queries, res):
        ids = [gold_parent.get(d, d) for d, _ in cands]
        seen, dedup = set(), []
        for i in ids:                     # collapse chunks of the same parent
            if i not in seen:
                seen.add(i)
                dedup.append(i)
        pq.append(per_query_metrics(dedup, q["gold_parent_id"], list(k_list)))
    return pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dssm_dir", default=None)
    ap.add_argument("--skip_grid", action="store_true")
    a = ap.parse_args()
    C.set_seed()

    raw = C.read_jsonl(os.path.join(C.CORPUS_DIR, "raw_docs.jsonl"))
    default_corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    parent_of = {d["doc_id"]: d["parent_id"] for d in default_corpus}
    qsets = {}
    for nm, fn in [("synthetic", "synthetic_test.jsonl"), ("handwritten", "handwritten_test.jsonl")]:
        p = os.path.join(C.EVAL_DIR, fn)
        if os.path.exists(p):
            qsets[nm] = C.read_jsonl(p)

    out = {"7_1_chunk_grid": {"protocol":
           "parent-document-level scoring (see module docstring); retriever = BM25 and "
           "MiniLM zero-shot, both rebuilt from scratch for every cell; identical query sets.",
           "cells": {}},
           "7_2_metadata_prefilter": {}}

    # ---------------------------------------------------------------- 7.1
    if not a.skip_grid:
        enc = DenseEncoder(C.MINILM, pooling="mean")
        for size in C.CHUNK_GRID_SIZES:
            for ov in C.CHUNK_GRID_OVERLAPS:
                if ov >= size:
                    continue
                t0 = time.time()
                corp = chunk_corpus(raw, size=size, overlap=ov)
                pmap = {d["doc_id"]: d["parent_id"] for d in corp}
                bm = BM25Retriever(corp)
                dn = DenseRetriever("mini", enc, corp)
                cell = {"n_chunks": len(corp),
                        "mean_chunk_chars": round(np.mean([len(d["text"]) for d in corp]), 1),
                        "build_seconds": round(time.time() - t0, 1)}
                for qs_name, queries in qsets.items():
                    for rn, arm in [("BM25", bm), ("MiniLM-zeroshot", dn)]:
                        pq = eval_parent_level(arm, queries, pmap)
                        cell[f"{qs_name}|{rn}"] = aggregate(pq)
                out["7_1_chunk_grid"]["cells"][f"size={size},overlap={ov}"] = cell
                print(f"[7.1] size={size} ov={ov} n_chunks={len(corp)} "
                      f"synthR@5(BM25)={cell['synthetic|BM25']['recall@5']['mean']:.3f} "
                      f"synthR@5(dense)={cell['synthetic|MiniLM-zeroshot']['recall@5']['mean']:.3f}",
                      flush=True)
                del bm, dn
        C.dump(out, os.path.join(C.RESULTS_DIR, "stage7_retrieval_upgrades.json"))
        del enc

    # ---------------------------------------------------------------- 7.2
    corpus = default_corpus
    cats = [d["category"] for d in corpus]
    idx_by_cat = {}
    for i, c in enumerate(cats):
        idx_by_cat.setdefault(c, []).append(i)
    bm = BM25Retriever(corpus)
    enc = DenseEncoder(a.dssm_dir or C.MINILM,
                       pooling=(json.load(open(os.path.join(a.dssm_dir, "train_meta.json")))["pooling"]
                                if a.dssm_dir else "mean"))
    dn = DenseRetriever("dense", enc, corpus)
    arm_name = "DSSM-infonce" if a.dssm_dir else "MiniLM-zeroshot"

    for qs_name, queries in qsets.items():
        block = {}
        rule_pred = [rule_categories(q["query"]) for q in queries]
        block["_rule_coverage"] = float(np.mean([p is not None for p in rule_pred]))
        block["_rule_accuracy_when_fired"] = float(np.mean(
            [q["category"] in p for q, p in zip(queries, rule_pred) if p is not None])) \
            if any(p is not None for p in rule_pred) else None
        for cond in ["none", "rule", "oracle"]:
            for rn, arm in [("BM25", bm), (arm_name, dn)]:
                pq, pool_frac = [], []
                for q, pred in zip(queries, rule_pred):
                    if cond == "none":
                        allowed = None
                    elif cond == "oracle":
                        allowed = np.array(idx_by_cat[q["category"]])
                    else:
                        if pred is None:
                            allowed = None
                        else:
                            ii = sorted({i for c in pred for i in idx_by_cat.get(c, [])})
                            allowed = np.array(ii) if ii else None
                    pool_frac.append(1.0 if allowed is None else len(allowed) / len(corpus))
                    cands = arm.search(q["query"], C.CANDIDATE_POOL, allowed=allowed)
                    pq.append(per_query_metrics([d for d, _ in cands], q["gold_doc_id"]))
                block[f"{cond}|{rn}"] = aggregate(pq)
                block[f"{cond}|{rn}"]["mean_searchable_fraction"] = float(np.mean(pool_frac))
                block[f"{cond}|{rn}"]["candidate_pool_reduction"] = float(1 - np.mean(pool_frac))
                print(f"[7.2] {qs_name} {cond:6s} {rn:16s} R@5="
                      f"{block[f'{cond}|{rn}']['recall@5']['mean']:.3f} "
                      f"pool={np.mean(pool_frac)*100:.0f}%", flush=True)
        out["7_2_metadata_prefilter"][qs_name] = block
    out["7_2_metadata_prefilter"]["_protocol"] = (
        "identical retriever and identical queries in all three conditions; only the set of "
        "searchable chunks changes. 'oracle' uses the gold chunk's own category and is an "
        "upper bound, not a shippable system. 'rule' uses regex over the query text only.")
    C.dump(out, os.path.join(C.RESULTS_DIR, "stage7_retrieval_upgrades.json"))


if __name__ == "__main__":
    main()
