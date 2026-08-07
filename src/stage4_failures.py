"""Stage 4 -- failure-mode taxonomy for queries the reranked pipeline still misses.

Definition of a failure: after the full pipeline (hybrid first stage -> cross-encoder
rerank of the top-50) the gold chunk is NOT in the top-5.

Procedure
  1. rebuild the exact winning pipeline and recompute the ranked lists
  2. take every failed query, sample 50 with a fixed seed (all of them if <50)
  3. for each, show the query, the gold chunk, and the top-5 actually returned
  4. qwen2.5-14b assigns one label from a CLOSED taxonomy and writes a one-line
     justification; the labels are then reviewed and the counts reported
  5. the category `eval_set_defect` is reported SEPARATELY because it is not a
     retrieval error at all -- it is the noise floor of the benchmark, i.e. the
     ceiling on any measurable score.

The taxonomy is closed and mutually exclusive; the model must pick exactly one.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from gen_queries import ollama, parse_json
from retrieval import (BM25Retriever, CrossEncoderReranker, DenseEncoder, DenseRetriever,
                       HybridRRF, per_query_metrics)

TAXONOMY = {
    "eval_set_defect": "the labelled gold is not actually the (uniquely) best answer: another "
                       "retrieved passage answers the question as well or better, or the question "
                       "is too generic for any single passage to be the right label, or the gold "
                       "does not really answer its own question. NOT a retrieval error.",
    "lexical_gap": "the query uses everyday/gym vocabulary and the gold uses clinical or academic "
                   "vocabulary (or vice versa) with almost no shared terms, so nothing connected "
                   "them.",
    "wrong_chunk_same_document": "the system retrieved a DIFFERENT chunk of the SAME source "
                                 "document as the gold; the topic is right but the specific "
                                 "passage is not.",
    "entity_confusion": "the query names a specific entity (a food, an exercise, a supplement) and "
                        "the system returned a near-identical sibling entity (a different cut, a "
                        "different preparation, a variant of the movement).",
    "too_broad_query": "the query is under-specified, so dozens of corpus passages are equally "
                       "plausible and the gold has no distinguishing signal.",
    "needs_synthesis": "answering requires combining two or more passages, or a comparison the "
                       "corpus only covers in pieces; no single chunk is a good answer.",
    "corpus_gap": "the corpus simply does not contain a good answer, and the gold is only a "
                  "weak/partial match that happened to be labelled.",
    "reranker_demotion": "the gold WAS inside the first-stage top-5 and the cross-encoder pushed "
                         "it out; the first stage was right and the reranker made it worse.",
}

PROMPT = """You are auditing a retrieval system for a fitness assistant.

The system failed: the passage labelled as the correct answer (GOLD) is not in the top 5 it returned.

USER QUERY:
{q}

GOLD PASSAGE (the labelled correct answer, actual rank {rank}):
{gold}

WHAT THE SYSTEM ACTUALLY RETURNED (top 5):
{got}

Choose EXACTLY ONE label that best explains this failure:

{tax}

Reply with only {{"label": "<one label>", "why": "<one sentence>"}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dssm_dir", default=None,
                    help="fine-tuned dense dir; if omitted use --dense_path zero-shot")
    ap.add_argument("--dense_path", default=C.BGE_SMALL)
    ap.add_argument("--pooling", default="cls")
    ap.add_argument("--query_prefix",
                    default="Represent this sentence for searching relevant passages: ")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--ce_dir", required=True)
    ap.add_argument("--k_rerank", type=int, default=50)
    ap.add_argument("--n_sample", type=int, default=50)
    ap.add_argument("--qset", default="synthetic")
    a = ap.parse_args()
    C.set_seed()

    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    by_id = {d["doc_id"]: d for d in corpus}
    texts = {d["doc_id"]: d["title"] + ". " + d["text"] for d in corpus}
    fn = {"synthetic": "synthetic_test.jsonl", "handwritten": "handwritten_test.jsonl"}[a.qset]
    queries = C.read_jsonl(os.path.join(C.EVAL_DIR, fn))

    if a.dssm_dir:
        meta = json.load(open(os.path.join(a.dssm_dir, "train_meta.json")))
        enc = DenseEncoder(a.dssm_dir, pooling=meta["pooling"])
        dense = DenseRetriever("dssm", enc, corpus)
        base_desc = f"Hybrid-weighted(alpha={a.alpha}) over BM25 + {a.dssm_dir}"
    else:
        enc = DenseEncoder(a.dense_path, pooling=a.pooling)
        dense = DenseRetriever("dense", enc, corpus, query_prefix=a.query_prefix)
        base_desc = f"Hybrid-weighted(alpha={a.alpha}) over BM25 + {a.dense_path} (zero-shot)"
    bm = BM25Retriever(corpus)
    from retrieval import HybridWeighted
    base = HybridWeighted(bm, dense, a.alpha)
    print("base pipeline:", base_desc)
    ce = CrossEncoderReranker(a.ce_dir)

    res = base.search_batch([q["query"] for q in queries], C.CANDIDATE_POOL)
    failures, first_stage_rank = [], []
    for q, cands in zip(queries, res):
        pre_ids = [d for d, _ in cands]
        ranked = ce.rerank(q["query"], cands[:a.k_rerank], texts)
        ids = [d for d, _ in ranked] + pre_ids[a.k_rerank:]
        m = per_query_metrics(ids, q["gold_doc_id"])
        if m["recall@5"] == 0.0:
            pre_rank = pre_ids.index(q["gold_doc_id"]) + 1 if q["gold_doc_id"] in pre_ids else -1
            failures.append({"qid": q.get("qid"), "query": q["query"],
                             "gold_doc_id": q["gold_doc_id"],
                             "gold_parent_id": q.get("gold_parent_id"),
                             "gold_category": q.get("category"),
                             "final_rank": m["_rank"], "first_stage_rank": pre_rank,
                             "top5": ids[:5]})
    print(f"{a.qset}: {len(failures)} failures out of {len(queries)} "
          f"(recall@5 = {1 - len(failures)/len(queries):.3f})")

    rng = random.Random(C.SEED)
    sample = failures if len(failures) <= a.n_sample else rng.sample(failures, a.n_sample)
    tax_txt = "\n".join(f'- "{k}": {v}' for k, v in TAXONOMY.items())

    def classify(f):
        g = by_id[f["gold_doc_id"]]
        got = "\n".join(
            f"{i+1}. [{d}] {by_id[d]['title']}: {by_id[d]['text'][:260]}"
            for i, d in enumerate(f["top5"]))
        r = ollama(PROMPT.format(q=f["query"], rank=f["final_rank"],
                                 gold=f"{g['title']}: {g['text'][:500]}", got=got, tax=tax_txt),
                   temperature=0.0, num_predict=160, fmt="json")
        j = parse_json(r, {}) or {}
        lab = j.get("label", "")
        if lab not in TAXONOMY:
            lab = "unclassified"
        return {**f, "label": lab, "why": str(j.get("why", ""))[:300]}

    with ThreadPoolExecutor(max_workers=6) as ex:
        labelled = list(ex.map(classify, sample))

    # deterministic override: if the gold was inside the first-stage top-5 and is not
    # in the final top-5, that IS reranker demotion, whatever the model said.
    n_override = 0
    for f in labelled:
        if 0 < f["first_stage_rank"] <= 5 and f["label"] != "reranker_demotion":
            f["label_llm"] = f["label"]
            f["label"] = "reranker_demotion"
            n_override += 1

    cnt = Counter(f["label"] for f in labelled)
    n = len(labelled)
    summary = {
        "query_set": a.qset,
        "pipeline": base_desc + f" -> cross-encoder rerank of top-{a.k_rerank} ({a.ce_dir})",
        "n_queries": len(queries),
        "n_failures_at_recall5": len(failures),
        "failure_rate": round(len(failures) / len(queries), 4),
        "n_sampled_for_analysis": n,
        "sampling": f"random.Random({C.SEED}).sample, uniform over failures",
        "deterministic_reranker_demotion_overrides": n_override,
        "taxonomy": TAXONOMY,
        "counts": dict(cnt),
        "share": {k: round(v / n, 4) for k, v in cnt.most_common()},
        "eval_set_defect_share": round(cnt.get("eval_set_defect", 0) / n, 4),
        "interpretation": (
            "eval_set_defect is reported separately because it bounds how high any score on "
            "this benchmark can go: if X% of the remaining failures are label noise rather "
            "than retrieval errors, then roughly X% of the residual error is not fixable by a "
            "better retriever."),
        "examples_per_label": {},
        "all_labelled": labelled,
    }
    for lab in cnt:
        ex1 = next(f for f in labelled if f["label"] == lab)
        g = by_id[ex1["gold_doc_id"]]
        summary["examples_per_label"][lab] = {
            "query": ex1["query"], "gold_title": g["title"],
            "gold_text_head": g["text"][:300],
            "final_rank_of_gold": ex1["final_rank"],
            "first_stage_rank_of_gold": ex1["first_stage_rank"],
            "top1_returned": {"doc_id": ex1["top5"][0],
                              "title": by_id[ex1["top5"][0]]["title"],
                              "text_head": by_id[ex1["top5"][0]]["text"][:300]},
            "why": ex1["why"],
        }
    C.dump(summary, os.path.join(C.RESULTS_DIR, f"stage4_failures_{a.qset}.json"))
    print(json.dumps(summary["share"], indent=2))


if __name__ == "__main__":
    main()
