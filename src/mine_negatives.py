"""Mine hard negatives for the cross-encoder from the first-stage retriever.

Only TRAIN-split queries are used, and only TRAIN-split chunks may become a
negative, so nothing the reranker sees at training time overlaps the test pool.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from retrieval import BM25Retriever, DenseEncoder, DenseRetriever, HybridRRF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default=C.MINILM)
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--n_neg", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(C.EVAL_DIR, "ce_negatives.jsonl"))
    a = ap.parse_args()

    C.set_seed()
    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    split = __import__("json").load(open(os.path.join(C.EVAL_DIR, "split.json")))
    train_corpus = [d for d in corpus if split.get(d["parent_id"]) == "train"]
    by_id = {d["doc_id"]: d for d in train_corpus}
    print(f"train-split chunks available as negatives: {len(train_corpus)}")

    train = [r for r in C.read_jsonl(os.path.join(C.EVAL_DIR, "train_queries.jsonl"))
             if r["gold_doc_id"] in by_id]
    qs = [r["query"] for r in train]

    bm = BM25Retriever(train_corpus)
    enc = DenseEncoder(a.dense, pooling=a.pooling)
    dn = DenseRetriever("dense", enc, train_corpus)
    hyb = HybridRRF([bm, dn])

    out, B = [], 256
    for i in range(0, len(qs), B):
        res = hyb.search_batch(qs[i:i + B], a.depth)
        for j, cands in enumerate(res):
            r = train[i + j]
            negs = [by_id[d]["title"] + ". " + by_id[d]["text"]
                    for d, _ in cands if d != r["gold_doc_id"]][:a.n_neg]
            if not negs:
                continue
            g = by_id[r["gold_doc_id"]]
            out.append({"query": r["query"], "pos_text": g["title"] + ". " + g["text"],
                        "neg_texts": negs})
        print(f"  mined {min(i+B, len(qs))}/{len(qs)}", flush=True)
    C.write_jsonl(out, a.out)


if __name__ == "__main__":
    main()
