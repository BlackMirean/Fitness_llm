"""Second step of hand-written-set annotation.

The pooled candidates (up to 26 per query) are too many to read end to end, so
qwen2.5-14b grades every pooled (query, candidate) pair on a 0-3 relevance
scale and the top-4 are written to a compact shortlist that the human annotator
then reads and adjudicates.  The LLM only *orders* candidates; it never assigns
the gold label -- the final gold in eval/handwritten_test.jsonl is the human's
choice, and queries whose shortlist contains nothing adequate are dropped.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from gen_queries import ollama, parse_json

GRADE = """Rate how well this passage answers the user's question, for a fitness app.

QUESTION: {q}

PASSAGE: {d}

Scale:
3 = directly and specifically answers the question
2 = clearly relevant and partially answers it
1 = same topic but does not answer the question
0 = off topic

Reply with only {{"score": <0-3>}}"""


def grade(args):
    q, c = args
    r = ollama(GRADE.format(q=q, d=f"{c['title']}. {c['text']}"), temperature=0.0,
               num_predict=20, fmt="json")
    j = parse_json(r, {}) or {}
    try:
        s = int(j.get("score", 0))
    except Exception:
        s = 0
    return max(0, min(3, s))


def main():
    pool = json.load(open(os.path.join(C.EVAL_DIR, "handwritten_pool.json")))
    jobs, index = [], []
    for p in pool:
        for c in p["candidates"]:
            jobs.append((p["query"], c))
            index.append((p["qi"], c["doc_id"]))
    print(f"grading {len(jobs)} pairs")
    with ThreadPoolExecutor(max_workers=12) as ex:
        scores = list(ex.map(grade, jobs))
    sc = {}
    for (qi, did), s in zip(index, scores):
        sc[(qi, did)] = s

    out_txt = []
    shortlist = []
    for p in pool:
        ranked = sorted(p["candidates"], key=lambda c: -sc[(p["qi"], c["doc_id"])])[:4]
        shortlist.append({"qi": p["qi"], "query": p["query"],
                          "cands": [{**c, "llm_score": sc[(p["qi"], c["doc_id"])]} for c in ranked]})
        out_txt.append(f"\n### Q{p['qi']}  {p['query']}")
        for c in ranked:
            out_txt.append(f"  [{c['doc_id']}] s={sc[(p['qi'], c['doc_id'])]} ({c['category']}) "
                           f"{c['title'][:80]}\n     {c['text'][:230]}")
    C.dump(shortlist, os.path.join(C.EVAL_DIR, "handwritten_shortlist.json"))
    with open(os.path.join(C.EVAL_DIR, "handwritten_shortlist.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_txt))
    print("wrote shortlist")


if __name__ == "__main__":
    main()
