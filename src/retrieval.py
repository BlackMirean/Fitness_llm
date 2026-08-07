"""Retrieval components + metrics.  Shared by every evaluation stage so that the
protocol is provably identical across ablation arms.

Arms implemented
  BM25            rank_bm25 Okapi BM25 over a simple English analyser
  DenseZeroShot   frozen pretrained encoder, mean pooling, cosine
  DSSM            the original author's two-tower architecture, fine-tuned
  Hybrid          RRF or weighted-score fusion of BM25 + dense
  CrossEncoder    BertForSequenceClassification reranker over top-K

Metrics: Recall@k, MRR@10, NDCG@10.  Every gold set has exactly one relevant
document, so NDCG@10 = 1/log2(rank+1) when rank<=10 else 0, and MRR@10 is the
reciprocal rank truncated at 10.
"""
import math
import os
import re
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------ analyser
STOP = set("""a an and are as at be by for from has have he in is it its of on that the to was were
will with what which who whom how why when where do does did i you your my me can could should would
about into over under than then there this these those if or not no yes but so such very much many
more most some any all each other s t don t re ve ll m""".split())
TOKEN = re.compile(r"[a-z0-9]+")


def analyse(text):
    return [w for w in TOKEN.findall(text.lower()) if w not in STOP and len(w) > 1]


# ------------------------------------------------------------------ BM25
class BM25Retriever:
    name = "BM25"

    def __init__(self, corpus):
        from rank_bm25 import BM25Okapi
        self.corpus = corpus
        self.ids = [d["doc_id"] for d in corpus]
        self.bm25 = BM25Okapi([analyse(d["title"] + " " + d["text"]) for d in corpus])

    def scores(self, query):
        return self.bm25.get_scores(analyse(query))

    def search(self, query, k=100, allowed=None):
        s = self.scores(query)
        return _topk(s, self.ids, k, allowed)

    def search_batch(self, queries, k=100):
        return [self.search(q, k) for q in queries]


def _topk(scores, ids, k, allowed=None):
    scores = np.asarray(scores, dtype=np.float32)
    if allowed is not None:
        mask = np.full(scores.shape, -1e9, dtype=np.float32)
        mask[allowed] = 0.0
        scores = scores + mask
    k = min(k, len(ids))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(ids[i], float(scores[i])) for i in idx]


# ------------------------------------------------------------------ dense
def mean_pool(last_hidden, attn):
    m = attn.unsqueeze(-1).float()
    return (last_hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


class DenseEncoder(nn.Module):
    """Shared-weight two-tower encoder.  `pooling='mean'` for sentence-transformer
    style backbones, `'cls'` for bge, `'pooler'` reproduces the original
    train_recall_model.py which used BertModel output[1] (the pooler)."""

    def __init__(self, model_name_or_path, pooling="mean"):
        super().__init__()
        from transformers import AutoTokenizer, AutoModel
        self.tok = AutoTokenizer.from_pretrained(model_name_or_path)
        self.bert = AutoModel.from_pretrained(model_name_or_path).to(DEVICE)
        self.pooling = pooling

    def encode_tokens(self, batch):
        out = self.bert(**batch)
        if self.pooling == "pooler" and getattr(out, "pooler_output", None) is not None:
            v = out.pooler_output
        elif self.pooling == "cls":
            v = out.last_hidden_state[:, 0]
        else:
            v = mean_pool(out.last_hidden_state, batch["attention_mask"])
        return torch.nn.functional.normalize(v, dim=-1)

    @torch.no_grad()
    def encode(self, texts, bs=128, maxlen=C.DSSM_MAXLEN, prefix=""):
        self.eval()
        vs = []
        for i in range(0, len(texts), bs):
            chunk = [prefix + t for t in texts[i:i + bs]]
            b = self.tok(chunk, padding=True, truncation=True, max_length=maxlen,
                         return_tensors="pt").to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                vs.append(self.encode_tokens(b).float().cpu())
        return torch.cat(vs).numpy()


class DenseRetriever:
    def __init__(self, name, encoder, corpus, doc_prefix="", query_prefix="", emb=None):
        self.name = name
        self.enc = encoder
        self.corpus = corpus
        self.ids = [d["doc_id"] for d in corpus]
        self.query_prefix = query_prefix
        if emb is None:
            emb = encoder.encode([d["title"] + ". " + d["text"] for d in corpus], prefix=doc_prefix)
        self.emb = emb.astype(np.float32)

    def scores_batch(self, queries):
        q = self.enc.encode(list(queries), prefix=self.query_prefix).astype(np.float32)
        return q @ self.emb.T

    def search(self, query, k=100, allowed=None):
        return _topk(self.scores_batch([query])[0], self.ids, k, allowed)

    def search_batch(self, queries, k=100):
        S = self.scores_batch(queries)
        return [_topk(S[i], self.ids, k) for i in range(len(queries))]


# ------------------------------------------------------------------ hybrid
class HybridRRF:
    """Reciprocal rank fusion.  k0=60 is the value from Cormack et al. 2009; we
    verify on the dev split that the metric is flat in k0 (see results)."""

    def __init__(self, arms, k0=60, depth=200, name="Hybrid-RRF"):
        self.arms, self.k0, self.depth, self.name = arms, k0, depth, name

    def search_batch(self, queries, k=100):
        per_arm = [a.search_batch(queries, self.depth) for a in self.arms]
        out = []
        for qi in range(len(queries)):
            fused = {}
            for arm in per_arm:
                for rank, (did, _) in enumerate(arm[qi]):
                    fused[did] = fused.get(did, 0.0) + 1.0 / (self.k0 + rank + 1)
            out.append(sorted(fused.items(), key=lambda x: -x[1])[:k])
        return out

    def search(self, q, k=100):
        return self.search_batch([q], k)[0]


class HybridWeighted:
    """alpha * zscore(dense) + (1-alpha) * zscore(bm25).  alpha is tuned on a
    held-out DEV query split, never on the test split."""

    def __init__(self, bm25, dense, alpha=0.5, name=None):
        self.bm25, self.dense, self.alpha = bm25, dense, alpha
        self.name = name or f"Hybrid-w(alpha={alpha})"
        self.ids = bm25.ids

    def search_batch(self, queries, k=100):
        D = self.dense.scores_batch(queries)
        out = []
        for qi, q in enumerate(queries):
            b = np.asarray(self.bm25.scores(q), dtype=np.float32)
            b = (b - b.mean()) / (b.std() + 1e-9)
            d = D[qi]
            d = (d - d.mean()) / (d.std() + 1e-9)
            out.append(_topk(self.alpha * d + (1 - self.alpha) * b, self.ids, k))
        return out

    def search(self, q, k=100):
        return self.search_batch([q], k)[0]


# ------------------------------------------------------------------ reranker
class CrossEncoderReranker:
    def __init__(self, path, maxlen=C.CE_MAXLEN, name="CE"):
        from transformers import AutoTokenizer, BertForSequenceClassification
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = BertForSequenceClassification.from_pretrained(path).to(DEVICE).eval()
        self.maxlen, self.name = maxlen, name

    @torch.no_grad()
    def rerank(self, query, cands, texts, bs=64):
        """cands: list of (doc_id, score).  texts: dict doc_id -> text."""
        pairs = [(query, texts[d]) for d, _ in cands]
        out = []
        for i in range(0, len(pairs), bs):
            sub = pairs[i:i + bs]
            b = self.tok([p[0] for p in sub], [p[1] for p in sub], padding=True,
                         truncation=True, max_length=self.maxlen, return_tensors="pt").to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                lg = self.model(**b).logits.float()
            out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
        s = np.concatenate(out)
        order = np.argsort(-s)
        return [(cands[i][0], float(s[i])) for i in order]


# ------------------------------------------------------------------ metrics
def rank_of_gold(ranked_ids, gold):
    for i, d in enumerate(ranked_ids):
        if d == gold:
            return i + 1
    return None


def per_query_metrics(ranked_ids, gold, k_list=C.K_LIST):
    r = rank_of_gold(ranked_ids, gold)
    m = {}
    for k in k_list:
        m[f"recall@{k}"] = 1.0 if (r is not None and r <= k) else 0.0
    m["mrr@10"] = (1.0 / r) if (r is not None and r <= 10) else 0.0
    m["ndcg@10"] = (1.0 / math.log2(r + 1)) if (r is not None and r <= 10) else 0.0
    m["_rank"] = r if r is not None else -1
    return m


def aggregate(per_query, n_boot=C.BOOTSTRAP_N, seed=C.SEED):
    """Mean +- bootstrap standard error over queries (1000 resamples)."""
    keys = [k for k in per_query[0] if not k.startswith("_")]
    arr = {k: np.array([p[k] for p in per_query], dtype=np.float64) for k in keys}
    rng = np.random.default_rng(seed)
    n = len(per_query)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {}
    for k, v in arr.items():
        boots = v[idx].mean(axis=1)
        out[k] = {"mean": float(v.mean()), "std": float(boots.std(ddof=1)),
                  "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    out["_n"] = n
    return out


def paired_bootstrap_delta(pq_a, pq_b, key, n_boot=C.BOOTSTRAP_N, seed=C.SEED):
    """Paired bootstrap on (b - a) for the same queries.  Returns mean delta,
    95% CI and a two-sided p-value estimate."""
    a = np.array([p[key] for p in pq_a], dtype=np.float64)
    b = np.array([p[key] for p in pq_b], dtype=np.float64)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"delta_mean": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_two_sided": float(min(1.0, p)), "n": int(len(d))}
