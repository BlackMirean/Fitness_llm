"""Stage 1 -- synthetic query generation (doc2query / BEIR style).

For a stratified sample of corpus chunks we ask qwen2.5-14b-instruct-q4km for
questions that a real fitness-app user would type and that THIS chunk answers.

Leakage control: the corpus is split at *parent document* level into a TRAIN
pool and a TEST pool before any generation happens.  Queries whose gold chunk
lives in the TRAIN pool are only ever used to fine-tune DSSM / the cross
encoder; queries whose gold chunk lives in the TEST pool are only ever used for
evaluation.  The retrieval index always contains the *whole* corpus, so the
zero-shot and fine-tuned arms search exactly the same 5.6k candidates.

Outputs
  eval/split.json              parent_id -> train|dev|test
  eval/synth_raw.jsonl         everything the model produced
  eval/train_queries.jsonl     training pairs
  eval/dev_queries.jsonl       for tuning hybrid alpha / RRF k0 only
  eval/synthetic_test.jsonl    the synthetic evaluation set (post-QC)
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

PROMPT = """You are helping build a retrieval benchmark for a fitness and nutrition assistant app.

Below is ONE passage from the app's knowledge base.

<passage>
{doc}
</passage>

Write {n} different questions that a REAL user of a fitness app would type, and that this specific passage answers.

Hard rules:
1. Do NOT copy any phrase of 4 or more consecutive words from the passage. Rephrase in a user's own words.
2. The question must be specific enough that this passage is clearly the right answer, not just any passage about the same broad topic.
3. Write the way a gym-goer or dieter actually writes: natural, direct, one or two sentences, no academic phrasing.
4. Never refer to "the passage", "the study", "the text", "this article" or "above".
5. Each question must be self-contained and understandable without seeing the passage.

Return ONLY a JSON object of the form {{"questions": ["...", "..."]}} containing exactly {n} questions."""

JUDGE = """You are auditing a retrieval benchmark for a fitness assistant.

QUESTION: {q}

PASSAGE (the labelled gold answer):
{doc}

Answer these four checks and reply with ONLY a JSON object.

"copied": true if the question reuses a span of 4+ consecutive words from the passage, else false.
"answered": true if this passage really does answer the question, else false.
"generic": true if this question is so broad that many DIFFERENT passages in a general fitness/nutrition knowledge base would answer it equally well (i.e. the gold label is not uniquely correct), else false.
"natural": true if a real fitness app user could plausibly type this, else false.

Format: {{"copied": bool, "answered": bool, "generic": bool, "natural": bool}}"""

_lock = threading.Lock()
_done = [0]


def ollama(prompt, temperature=0.7, seed=C.SEED, num_predict=400, fmt=None):
    body = {"model": C.OLLAMA_MODEL, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "seed": seed,
                        "num_predict": num_predict, "num_ctx": 4096}}
    if fmt:
        body["format"] = fmt
    for attempt in range(3):
        try:
            r = requests.post(C.OLLAMA_URL, json=body, timeout=600)
            if r.status_code == 200:
                return r.json().get("response", "")
        except Exception as e:
            print(f"  [ollama err] {e}")
        time.sleep(3)
    return ""


def parse_json(s, default=None):
    s = s.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"(\[.*\]|\{.*\})", s, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    return default


# ---------------------------------------------------------------- splitting
def make_split(corpus, seed=C.SEED):
    parents = sorted({d["parent_id"] for d in corpus})
    rng = random.Random(seed)
    rng.shuffle(parents)
    n = len(parents)
    n_test, n_dev = int(0.28 * n), int(0.07 * n)
    split = {}
    for p in parents[:n_test]:
        split[p] = "test"
    for p in parents[n_test:n_test + n_dev]:
        split[p] = "dev"
    for p in parents[n_test + n_dev:]:
        split[p] = "train"
    return split


def stratified_sample(cands, k, seed):
    """Proportional-ish stratified sample over `category`, capped so that the
    huge USDA slice cannot swamp the query set."""
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for d in cands:
        by_cat[d["category"]].append(d)
    cats = sorted(by_cat)
    # cap any single category at 30% of the sample
    cap = max(1, int(0.30 * k))
    quota = {c: min(cap, max(1, round(k * len(by_cat[c]) / len(cands)))) for c in cats}
    # redistribute the shortfall to the categories that still have room
    while sum(quota.values()) < k:
        room = [c for c in cats if quota[c] < min(cap, len(by_cat[c]))]
        if not room:
            break
        for c in room:
            if sum(quota.values()) >= k:
                break
            quota[c] += 1
    out = []
    for c in cats:
        pool = by_cat[c]
        rng.shuffle(pool)
        out += pool[:min(quota[c], len(pool))]
    rng.shuffle(out)
    return out[:k]


# ---------------------------------------------------------------- generation
def gen_for_doc(d, n_q, seed):
    txt = d["text"][:2400]
    raw = ollama(PROMPT.format(doc=f"{d['title']}. {txt}", n=n_q), seed=seed, fmt="json")
    j = parse_json(raw, {})
    qs = j.get("questions", []) if isinstance(j, dict) else (j if isinstance(j, list) else [])
    if not isinstance(qs, list):
        qs = []
    qs = qs[:n_q]
    out = []
    for q in qs:
        if isinstance(q, str) and 15 <= len(q.strip()) <= 300:
            out.append(q.strip())
    with _lock:
        _done[0] += 1
        if _done[0] % 50 == 0:
            print(f"  generated for {_done[0]} docs", flush=True)
    return [{"query": q, "gold_doc_id": d["doc_id"], "gold_parent_id": d["parent_id"],
             "gold_title": d["title"], "category": d["category"], "source": d["source"]}
            for q in out]


def run_gen(docs, n_q, seed, workers=8):
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(lambda d: gen_for_doc(d, n_q, seed), docs):
            rows += r
    return rows


# ---------------------------------------------------------------- LLM audit
def audit_one(row, corpus_by_id):
    d = corpus_by_id[row["gold_doc_id"]]
    raw = ollama(JUDGE.format(q=row["query"], doc=f"{d['title']}. {d['text'][:2200]}"),
                 temperature=0.0, num_predict=120, fmt="json")
    j = parse_json(raw, {}) or {}
    with _lock:
        _done[0] += 1
        if _done[0] % 50 == 0:
            print(f"  audited {_done[0]}", flush=True)
    return {**row, "audit": {k: bool(j.get(k, True if k != "generic" and k != "copied" else False))
                             for k in ("copied", "answered", "generic", "natural")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train_docs", type=int, default=1100)
    ap.add_argument("--n_test_docs", type=int, default=300)
    ap.add_argument("--n_dev_docs", type=int, default=120)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    C.set_seed()
    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    by_id = {d["doc_id"]: d for d in corpus}
    split = make_split(corpus)
    C.dump(split, os.path.join(C.EVAL_DIR, "split.json"))
    print("split parents:", Counter(split.values()))

    # only chunks with enough substance can be a gold answer
    ok = [d for d in corpus if len(d["text"]) >= 300]
    pools = {s: [d for d in ok if split[d["parent_id"]] == s] for s in ("train", "dev", "test")}
    print({k: len(v) for k, v in pools.items()})

    t0 = time.time()
    print("== generating TEST queries (2 per doc) ==")
    _done[0] = 0
    test_docs = stratified_sample(pools["test"], a.n_test_docs, C.SEED)
    test_rows = run_gen(test_docs, 2, C.SEED, a.workers)
    print(f"  {len(test_rows)} raw test queries in {time.time()-t0:.0f}s")

    print("== generating DEV queries (1 per doc) ==")
    _done[0] = 0
    dev_docs = stratified_sample(pools["dev"], a.n_dev_docs, C.SEED + 1)
    dev_rows = run_gen(dev_docs, 1, C.SEED + 1, a.workers)

    print("== generating TRAIN queries (1 per doc) ==")
    _done[0] = 0
    train_docs = stratified_sample(pools["train"], a.n_train_docs, C.SEED + 2)
    train_rows = run_gen(train_docs, 1, C.SEED + 2, a.workers)
    print(f"  train={len(train_rows)} dev={len(dev_rows)}  total {time.time()-t0:.0f}s")

    for r in test_rows:
        r["split"] = "test"
    for r in dev_rows:
        r["split"] = "dev"
    for r in train_rows:
        r["split"] = "train"
    C.write_jsonl(test_rows + dev_rows + train_rows,
                  os.path.join(C.EVAL_DIR, "synth_raw.jsonl"))

    # ---------------- automatic audit of the TEST set (every query) ----------
    print("== LLM audit of every test query ==")
    _done[0] = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        audited = list(ex.map(lambda r: audit_one(r, by_id), test_rows))
    C.write_jsonl(audited, os.path.join(C.EVAL_DIR, "synth_test_audited.jsonl"))

    kept = [r for r in audited
            if r["audit"]["answered"] and r["audit"]["natural"]
            and not r["audit"]["copied"] and not r["audit"]["generic"]]
    # at most one query per gold chunk survives, to avoid near-duplicate queries
    seen, dedup = set(), []
    rng = random.Random(C.SEED)
    rng.shuffle(kept)
    for r in kept:
        if r["gold_doc_id"] in seen:
            continue
        seen.add(r["gold_doc_id"])
        dedup.append(r)
    dedup = sorted(dedup, key=lambda r: r["gold_doc_id"])[:500]
    for i, r in enumerate(dedup):
        r["qid"] = f"syn-{i:04d}"
    C.write_jsonl(dedup, os.path.join(C.EVAL_DIR, "synthetic_test.jsonl"))

    for i, r in enumerate(train_rows):
        r["qid"] = f"tr-{i:05d}"
    for i, r in enumerate(dev_rows):
        r["qid"] = f"dev-{i:04d}"
    C.write_jsonl(train_rows, os.path.join(C.EVAL_DIR, "train_queries.jsonl"))
    C.write_jsonl(dev_rows, os.path.join(C.EVAL_DIR, "dev_queries.jsonl"))

    rej = Counter()
    for r in audited:
        a_ = r["audit"]
        if a_["copied"]:
            rej["copied_verbatim"] += 1
        if not a_["answered"]:
            rej["not_answered_by_gold"] += 1
        if a_["generic"]:
            rej["multiple_valid_golds"] += 1
        if not a_["natural"]:
            rej["unnatural_phrasing"] += 1
    stats = {
        "n_test_docs_sampled": len(test_docs),
        "n_raw_test_queries": len(audited),
        "n_after_llm_audit": len(kept),
        "n_after_one_per_chunk_dedup_and_cap": len(dedup),
        "llm_audit_rejection_rate": round(1 - len(kept) / max(len(audited), 1), 4),
        "rejection_reason_counts_non_exclusive": dict(rej),
        "category_distribution_final": dict(Counter(r["category"] for r in dedup)),
        "source_distribution_final": dict(Counter(r["source"] for r in dedup)),
        "n_train_queries": len(train_rows), "n_dev_queries": len(dev_rows),
        "generation_model": C.OLLAMA_MODEL,
        "wall_seconds": round(time.time() - t0, 1),
    }
    C.dump(stats, os.path.join(C.EVAL_DIR, "synth_gen_stats.json"))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
