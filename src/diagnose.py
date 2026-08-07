"""Diagnostics for the two NEGATIVE results in stage 2/3.

(1) `dssm_orig_pairwise` scores 0.000.  Is that a bug or a genuine representation
    collapse?  Test: encode 2,000 corpus chunks and measure how much variance the
    embeddings actually have.  If every document maps to nearly the same vector,
    cosine ranking is arbitrary and 0.000 is the honest number.

(2) the cross-encoder REDUCES NDCG@10.  Is the model broken, or is it fine at the
    task it was trained on and simply not better than the first stage at the top of
    the list?  Test: pairwise accuracy on held-out DEV queries (gold chunk vs a
    mined hard negative), plus the CE's score separation.

Outputs results/diagnostics.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from retrieval import (BM25Retriever, CrossEncoderReranker, DenseEncoder, DenseRetriever,
                       HybridRRF)


def embed_stats(path, pooling, corpus, n=2000):
    enc = DenseEncoder(path, pooling=pooling)
    docs = [f"{d['title']}. {d['text']}" for d in corpus[:n]]
    E = enc.encode(docs)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    mu = E.mean(0)
    sims = E @ E[:400].T
    off = sims[np.triu_indices(min(400, len(E)), k=1)] if len(E) >= 400 else sims.ravel()
    del enc
    torch.cuda.empty_cache()
    return {
        "n_docs_encoded": int(len(E)),
        "mean_pairwise_cosine_between_DIFFERENT_docs": float(off.mean()),
        "std_pairwise_cosine": float(off.std()),
        "mean_vector_norm_before_renorm": float(np.linalg.norm(mu)),
        "per_dimension_std_mean": float(E.std(axis=0).mean()),
        "interpretation": ("mean pairwise cosine near 1.0 with tiny std == representation "
                           "collapse: every document has effectively the same embedding, so "
                           "ranking by cosine is arbitrary."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dssm_dirs", nargs="*", default=[])
    ap.add_argument("--ce_dirs", nargs="*", default=[])
    a = ap.parse_args()
    C.set_seed()
    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    by_id = {d["doc_id"]: d for d in corpus}
    texts = {d["doc_id"]: d["title"] + ". " + d["text"] for d in corpus}
    out = {"embedding_collapse_check": {}, "cross_encoder_check": {}}

    for d in a.dssm_dirs:
        meta = json.load(open(os.path.join(d, "train_meta.json")))
        nm = os.path.basename(d.rstrip("/"))
        out["embedding_collapse_check"][nm] = {
            **embed_stats(d, meta["pooling"], corpus),
            "train_meta": {k: meta[k] for k in ("objective", "unfreeze", "pooling",
                                                "trainable_params", "total_params",
                                                "loss_per_epoch")},
        }
        print(nm, out["embedding_collapse_check"][nm]["mean_pairwise_cosine_between_DIFFERENT_docs"])

    # ---- CE pairwise accuracy on DEV (never seen in CE training: CE trained on TRAIN split)
    if a.ce_dirs:
        dev = [q for q in C.read_jsonl(os.path.join(C.EVAL_DIR, "dev_queries.jsonl"))
               if q["gold_doc_id"] in by_id]
        bm = BM25Retriever(corpus)
        enc = DenseEncoder(C.MINILM, pooling="mean")
        dn = DenseRetriever("m", enc, corpus)
        hyb = HybridRRF([bm, dn])
        res = hyb.search_batch([q["query"] for q in dev], 50)
        pairs = []
        for q, cands in zip(dev, res):
            negs = [d for d, _ in cands if d != q["gold_doc_id"]]
            if negs:
                pairs.append((q["query"], q["gold_doc_id"], negs[0], negs[min(20, len(negs)-1)]))
        del enc, dn
        torch.cuda.empty_cache()
        for cd in a.ce_dirs:
            ce = CrossEncoderReranker(cd)
            nm = os.path.basename(cd.rstrip("/"))

            def score(q, d):
                return ce.rerank(q, [(d, 0.0)], texts)[0][1]

            sp, sn1, sn20 = [], [], []
            for q, g, n1, n20 in pairs:
                r = ce.rerank(q, [(g, 0), (n1, 0), (n20, 0)], texts)
                m = dict(r)
                sp.append(m[g]); sn1.append(m[n1]); sn20.append(m[n20])
            sp, sn1, sn20 = map(np.array, (sp, sn1, sn20))
            out["cross_encoder_check"][nm] = {
                "n_dev_pairs": int(len(sp)),
                "pairwise_accuracy_vs_hardest_negative": float((sp > sn1).mean()),
                "pairwise_accuracy_vs_rank20_negative": float((sp > sn20).mean()),
                "mean_score_gold": float(sp.mean()), "mean_score_hard_neg": float(sn1.mean()),
                "mean_score_rank20_neg": float(sn20.mean()),
                "score_std_gold": float(sp.std()), "score_std_hard_neg": float(sn1.std()),
                "train_meta": json.load(open(os.path.join(cd, "train_meta.json"))),
                "interpretation": ("high accuracy against a rank-20 negative but ~chance accuracy "
                                   "against the rank-1 negative means the reranker learned the easy "
                                   "part of the problem and cannot resolve the top of the list, "
                                   "which is exactly where reranking has to win."),
            }
            print(nm, out["cross_encoder_check"][nm]["pairwise_accuracy_vs_hardest_negative"],
                  out["cross_encoder_check"][nm]["pairwise_accuracy_vs_rank20_negative"])
            del ce
            torch.cuda.empty_cache()

    C.dump(out, os.path.join(C.RESULTS_DIR, "diagnostics.json"))


if __name__ == "__main__":
    main()
