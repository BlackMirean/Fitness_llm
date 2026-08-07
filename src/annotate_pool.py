"""Build the annotation pool for the hand-written query set (see
handwritten_queries.py for the labelling protocol)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from handwritten_queries import QUERIES
from retrieval import BM25Retriever, DenseEncoder, DenseRetriever


def main():
    C.set_seed()
    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    by_id = {d["doc_id"]: d for d in corpus}
    bm = BM25Retriever(corpus)
    mini = DenseRetriever("mini", DenseEncoder(C.MINILM, "mean").cuda(), corpus)
    bge = DenseRetriever("bge", DenseEncoder(C.BGE_SMALL, "cls").cuda(), corpus,
                         query_prefix="Represent this sentence for searching relevant passages: ")

    pool = []
    r_bm = bm.search_batch(QUERIES, 20)
    r_mi = mini.search_batch(QUERIES, 20)
    r_bg = bge.search_batch(QUERIES, 20)
    for i, q in enumerate(QUERIES):
        seen, cands = set(), []
        for src, res in (("bm25", r_bm[i]), ("minilm", r_mi[i]), ("bge", r_bg[i])):
            for rank, (d, _) in enumerate(res):
                if d in seen:
                    continue
                seen.add(d)
                cands.append({"doc_id": d, "first_seen": f"{src}@{rank+1}",
                              "title": by_id[d]["title"], "category": by_id[d]["category"],
                              "source": by_id[d]["source"],
                              "text": by_id[d]["text"][:330]})
        pool.append({"qi": i, "query": q, "candidates": cands[:26]})
    C.dump(pool, os.path.join(C.EVAL_DIR, "handwritten_pool.json"))

    with open(os.path.join(C.EVAL_DIR, "handwritten_pool.txt"), "w", encoding="utf-8") as f:
        for p in pool:
            f.write(f"\n\n########## Q{p['qi']}: {p['query']}\n")
            for c in p["candidates"]:
                f.write(f"  [{c['doc_id']}] ({c['first_seen']}, {c['category']}) "
                        f"{c['title'][:90]}\n      {c['text'][:300]}\n")
    print("wrote pool")


if __name__ == "__main__":
    main()
