"""Stage 2 + 3 -- the retrieval ablation and the rerank cost/benefit study.

Protocol (identical for every arm, this is the whole point of the file):
  * index          = ALL 5,659 corpus chunks, no per-arm filtering
  * query sets     = eval/synthetic_test.jsonl and eval/handwritten_test.jsonl
  * relevance      = exactly one gold chunk per query
  * candidate pool = top-100 from the first stage; the reranker may only
                     reorder that pool, it can never add a document
  * metrics        = Recall@{1,5,10,50}, MRR@10, NDCG@10
  * dispersion     = 1000-sample bootstrap over queries (mean +- bootstrap SE);
                     for the trained arms we additionally train 3 seeds and
                     report the across-seed spread separately.
  * fusion weights = alpha (weighted) and k0 (RRF) are chosen on the DEV query
                     split only, never on either test set.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from retrieval import (BM25Retriever, CrossEncoderReranker, DenseEncoder, DenseRetriever,
                       HybridRRF, HybridWeighted, aggregate, paired_bootstrap_delta,
                       per_query_metrics)


def load_queries(path):
    return C.read_jsonl(path)


def eval_arm(arm, queries, depth=C.CANDIDATE_POOL):
    qs = [q["query"] for q in queries]
    t0 = time.time()
    res = arm.search_batch(qs, depth)
    dt = time.time() - t0
    pq = []
    for q, cands in zip(queries, res):
        m = per_query_metrics([d for d, _ in cands], q["gold_doc_id"])
        m["_qid"] = q.get("qid", "")
        pq.append(m)
    return pq, res, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dssm_dirs", nargs="*", default=[])
    ap.add_argument("--ce_dirs", nargs="*", default=[])
    ap.add_argument("--out", default=os.path.join(C.RESULTS_DIR, "stage2_retrieval.json"))
    a = ap.parse_args()

    C.set_seed()
    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    texts = {d["doc_id"]: d["title"] + ". " + d["text"] for d in corpus}
    qsets = {}
    for nm, fn in [("synthetic", "synthetic_test.jsonl"), ("handwritten", "handwritten_test.jsonl")]:
        p = os.path.join(C.EVAL_DIR, fn)
        if os.path.exists(p):
            qsets[nm] = load_queries(p)
    dev = load_queries(os.path.join(C.EVAL_DIR, "dev_queries.jsonl"))
    dev = [d for d in dev if d["gold_doc_id"] in texts]
    print({k: len(v) for k, v in qsets.items()}, "dev:", len(dev))

    results = {"protocol": {
        "index_size_chunks": len(corpus),
        "candidate_pool_depth": C.CANDIDATE_POOL,
        "relevant_per_query": 1,
        "bootstrap_resamples": C.BOOTSTRAP_N,
        "query_sets": {k: len(v) for k, v in qsets.items()},
        "dev_queries_for_fusion_tuning": len(dev),
    }, "arms": {}, "per_query": {}, "latency_index_build_s": {}}

    arms = {}
    # ---------------------------------------------------------------- BM25
    t = time.time(); arms["BM25"] = BM25Retriever(corpus)
    results["latency_index_build_s"]["BM25"] = round(time.time() - t, 2)

    # ------------------------------------------------------- dense zero-shot
    zs = {}
    for nm, path, pool, qpref in [
            ("Dense-zeroshot-MiniLM", C.MINILM, "mean", ""),
            ("Dense-zeroshot-BGEsmall", C.BGE_SMALL, "cls",
             "Represent this sentence for searching relevant passages: ")]:
        t = time.time()
        enc = DenseEncoder(path, pooling=pool).to(torch.device("cuda:0"))
        r = DenseRetriever(nm, enc, corpus, query_prefix=qpref)
        results["latency_index_build_s"][nm] = round(time.time() - t, 2)
        arms[nm] = r
        zs[nm] = r
        del enc

    # ------------------------------------------------------------ DSSM arms
    dssm_arms = {}
    for d in a.dssm_dirs:
        meta = json.load(open(os.path.join(d, "train_meta.json")))
        nm = os.path.basename(d.rstrip("/"))
        t = time.time()
        enc = DenseEncoder(d, pooling=meta["pooling"]).to(torch.device("cuda:0"))
        r = DenseRetriever(nm, enc, corpus)
        results["latency_index_build_s"][nm] = round(time.time() - t, 2)
        arms[nm] = r
        dssm_arms[nm] = r
        results.setdefault("dssm_meta", {})[nm] = meta

    # ------------------------------------------------- pick the best dense arm
    def dev_score(arm):
        pq, _, _ = eval_arm(arm, dev, 50)
        return float(np.mean([p["ndcg@10"] for p in pq]))

    dev_scores = {nm: dev_score(r) for nm, r in arms.items()}
    results["dev_ndcg10_for_selection"] = dev_scores
    print("dev NDCG@10:", json.dumps(dev_scores, indent=2))
    best_dense_name = max([n for n in arms if n != "BM25"], key=lambda n: dev_scores[n])
    print("best dense arm on dev:", best_dense_name)
    results["best_dense_arm"] = best_dense_name
    best_dense = arms[best_dense_name]

    # ------------------------------------------------------------- hybrids
    alpha_grid = [0.1, 0.3, 0.5, 0.7, 0.9]
    alpha_dev = {}
    for al in alpha_grid:
        h = HybridWeighted(arms["BM25"], best_dense, al)
        alpha_dev[al] = dev_score(h)
    best_alpha = max(alpha_grid, key=lambda x: alpha_dev[x])
    results["hybrid_alpha_dev_sweep"] = {str(k): v for k, v in alpha_dev.items()}
    results["hybrid_alpha_chosen"] = best_alpha

    k0_grid = [10, 30, 60, 100]
    k0_dev = {}
    for k0 in k0_grid:
        k0_dev[k0] = dev_score(HybridRRF([arms["BM25"], best_dense], k0=k0))
    best_k0 = max(k0_grid, key=lambda x: k0_dev[x])
    results["hybrid_rrf_k0_dev_sweep"] = {str(k): v for k, v in k0_dev.items()}
    results["hybrid_rrf_k0_chosen"] = best_k0

    arms[f"Hybrid-RRF(BM25+{best_dense_name})"] = HybridRRF(
        [arms["BM25"], best_dense], k0=best_k0)
    arms[f"Hybrid-weighted(alpha={best_alpha})"] = HybridWeighted(
        arms["BM25"], best_dense, best_alpha)

    # ------------------------------------------------------------- evaluate
    stored = {}
    for qs_name, queries in qsets.items():
        results["arms"][qs_name] = {}
        results["per_query"][qs_name] = {}
        for nm, arm in arms.items():
            pq, res, dt = eval_arm(arm, queries, C.CANDIDATE_POOL)
            results["arms"][qs_name][nm] = aggregate(pq)
            results["arms"][qs_name][nm]["_search_wall_s"] = round(dt, 2)
            results["per_query"][qs_name][nm] = pq
            stored[(qs_name, nm)] = (queries, res, pq)
            print(f"[{qs_name}] {nm:38s} R@5={results['arms'][qs_name][nm]['recall@5']['mean']:.3f} "
                  f"NDCG@10={results['arms'][qs_name][nm]['ndcg@10']['mean']:.3f}")

    # ------------------------------------------------------------- rerank
    if a.ce_dirs:
        # base arm chosen on DEV only, never on either test set
        base_name = max([n for n in arms if n.startswith("Hybrid")],
                        key=lambda n: dev_score(arms[n]))
        results["rerank_base_arm"] = base_name
        results["rerank"] = {}
        results["rerank_seed_spread"] = {}
        for ce_i, ce_dir in enumerate(a.ce_dirs):
            ce = CrossEncoderReranker(ce_dir)
            ce_tag = os.path.basename(ce_dir.rstrip("/"))
            for qs_name, queries in qsets.items():
                results["rerank"].setdefault(qs_name, {})
                _, res, pq_base = stored[(qs_name, base_name)]
                for K in C.RERANK_K_GRID:
                    pq, lat_re = [], []
                    for q, cands in zip(queries, res):
                        top = cands[:K]
                        t0 = time.time()
                        ranked = ce.rerank(q["query"], top, texts)
                        lat_re.append((time.time() - t0) * 1000.0)
                        ids = [d for d, _ in ranked] + [d for d, _ in cands[K:]]
                        m = per_query_metrics(ids, q["gold_doc_id"])
                        m["_qid"] = q.get("qid", "")
                        pq.append(m)
                    agg = aggregate(pq)
                    agg["_search_wall_s"] = round(sum(lat_re) / 1000.0, 2)
                    agg["rerank_latency_ms"] = {
                        "p50": float(np.percentile(lat_re, 50)),
                        "p95": float(np.percentile(lat_re, 95)),
                        "mean": float(np.mean(lat_re))}
                    agg["delta_vs_base"] = {
                        "recall@5": paired_bootstrap_delta(pq_base, pq, "recall@5"),
                        "recall@10": paired_bootstrap_delta(pq_base, pq, "recall@10"),
                        "ndcg@10": paired_bootstrap_delta(pq_base, pq, "ndcg@10"),
                        "mrr@10": paired_bootstrap_delta(pq_base, pq, "mrr@10")}
                    results["rerank"][qs_name][f"{ce_tag}|K={K}"] = agg
                    if ce_i == 0:
                        results["per_query"][qs_name][f"{base_name}+CE(K={K})"] = pq
                    results["rerank_seed_spread"].setdefault(
                        f"{qs_name}|K={K}", {}).setdefault("ndcg@10", []).append(
                            agg["ndcg@10"]["mean"])
                    results["rerank_seed_spread"][f"{qs_name}|K={K}"].setdefault(
                        "recall@5", []).append(agg["recall@5"]["mean"])
                    print(f"[{qs_name}] {ce_tag} K={K:3d}  NDCG@10={agg['ndcg@10']['mean']:.3f} "
                          f"(delta {agg['delta_vs_base']['ndcg@10']['delta_mean']:+.4f}, "
                          f"p={agg['delta_vs_base']['ndcg@10']['p_two_sided']:.3f}) "
                          f"rerank_p50={agg['rerank_latency_ms']['p50']:.0f}ms", flush=True)
            del ce
            torch.cuda.empty_cache()

    # ------------------------------------------- stage 3: first-stage latency
    results["stage3_first_stage_latency_ms"] = {}
    for nm in [ "BM25", best_dense_name, base_name if a.ce_dirs else best_dense_name ]:
        if nm not in arms:
            continue
        lat = []
        for q in qsets["synthetic"][:150]:
            t0 = time.time()
            arms[nm].search_batch([q["query"]], C.CANDIDATE_POOL)
            lat.append((time.time() - t0) * 1000.0)
        results["stage3_first_stage_latency_ms"][nm] = {
            "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
            "mean": float(np.mean(lat)), "n": len(lat),
            "protocol": "single-query (batch size 1) on the full 5,659-chunk index, "
                        "RTX 5090, measured while the Ollama server was also resident."}
        print(f"[latency] {nm}: p50={results['stage3_first_stage_latency_ms'][nm]['p50']:.1f}ms")

    C.dump(results, a.out)


if __name__ == "__main__":
    main()
