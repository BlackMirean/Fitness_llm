"""Stage 1b -- freeze the adjudicated hand-written set into eval/handwritten_test.jsonl.

Input : eval/handwritten_gold_adjudicated.json  (single-adjudicator decisions over
        the pooled + LLM-ranked shortlist)
Output: eval/handwritten_test.jsonl             (one gold chunk per kept query)
        eval/handwritten_stats.json             (drop rate, confidence mix)
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def main():
    adj = json.load(open(os.path.join(C.EVAL_DIR, "handwritten_gold_adjudicated.json")))
    corpus = {d["doc_id"]: d for d in C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))}
    rows, missing = [], []
    for k in adj["kept"]:
        d = corpus.get(k["gold_doc_id"])
        if d is None:
            missing.append(k["gold_doc_id"])
            continue
        rows.append({"qid": f"hw-{k['qi']:03d}", "query": k["query"],
                     "gold_doc_id": d["doc_id"], "gold_parent_id": d["parent_id"],
                     "gold_title": d["title"], "category": d["category"],
                     "source": d["source"], "confidence": k.get("confidence", "high"),
                     "adjudication_reason": k.get("reason", ""), "set": "handwritten"})
    C.write_jsonl(rows, os.path.join(C.EVAL_DIR, "handwritten_test.jsonl"))
    n_all = len(adj["kept"]) + len(adj["dropped"])
    C.dump({
        "n_written": n_all,
        "n_kept": len(rows),
        "n_dropped_no_answer_in_corpus": len(adj["dropped"]),
        "drop_rate": round(len(adj["dropped"]) / n_all, 4),
        "gold_ids_not_in_corpus": missing,
        "confidence_mix": dict(Counter(r["confidence"] for r in rows)),
        "category_mix": dict(Counter(r["category"] for r in rows)),
        "source_mix": dict(Counter(r["source"] for r in rows)),
        "dropped_examples": adj["dropped"][:5],
        "protocol": ("queries written before looking at the corpus; candidate pool = BM25 top-20 "
                     "UNION MiniLM-zero-shot top-20 UNION BGE-small-zero-shot top-20; "
                     "qwen2.5-14b graded every pooled pair 0-3 and the top-4 formed a shortlist; "
                     "a single adjudicator then picked the one gold chunk per query or dropped "
                     "the query. Known bias: gold can only be a chunk that at least one of the "
                     "three first-stage systems surfaced in its top-20 (standard TREC pooling "
                     "bias), so those systems' recall is mildly optimistic."),
    }, os.path.join(C.EVAL_DIR, "handwritten_stats.json"))


if __name__ == "__main__":
    main()
