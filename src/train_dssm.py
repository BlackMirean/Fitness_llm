"""Stage 2 -- DSSM two-tower recall model.

Keeps the original author's architecture (train_recall_model.py):
  * ONE BertModel, weight-shared between the query tower and the doc tower
  * cosine similarity divided by a temperature t = 0.05
  * selective parameter freezing

Two training objectives are supported so the report can separate
"architecture" from "objective":

  --objective pairwise   faithful replication of the original recipe:
                         sigmoid(cos/t) with BCE against 0/1 labels and
                         randomly sampled negatives, pooler output, only
                         `pooler.dense` trainable.

  --objective infonce    the modernisation: in-batch negatives with a softmax
                         cross-entropy (InfoNCE) over cos/t.  Same tower, same
                         temperature; only the loss and the unfreezing change.

Why change it: with sigmoid+BCE on independently sampled pairs the model only
ever sees one negative per positive and the loss saturates as soon as random
negatives become easy, which is exactly what happens on a 5.6k-chunk corpus.
InfoNCE contrasts each query against the other 63 documents in the batch, i.e.
63 negatives per step at no extra forward cost, and directly optimises the
ranking objective the retriever is evaluated on.
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from retrieval import DenseEncoder, DEVICE


class DSSM(nn.Module):
    """Shared-weight two-tower; identical in spirit to the original class."""

    def __init__(self, backbone, t=C.DSSM_TEMP, pooling="mean"):
        super().__init__()
        self.enc = DenseEncoder(backbone, pooling=pooling)
        self.t = t

    def forward(self, x1, x2):
        v1 = self.enc.encode_tokens(x1)     # L2-normalised
        v2 = self.enc.encode_tokens(x2)
        return v1, v2


def set_trainable(model, mode):
    n_train = 0
    for name, p in model.named_parameters():
        if mode == "pooler_only":
            p.requires_grad = "pooler.dense" in name
        elif mode == "last2":
            p.requires_grad = ("encoder.layer.10." in name or "encoder.layer.11." in name
                               or "pooler.dense" in name)
        else:  # full
            p.requires_grad = True
        n_train += p.numel() if p.requires_grad else 0
    return n_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=C.MINILM)
    ap.add_argument("--objective", default="infonce", choices=["infonce", "pairwise"])
    ap.add_argument("--unfreeze", default="full", choices=["full", "last2", "pooler_only"])
    ap.add_argument("--pooling", default="mean", choices=["mean", "cls", "pooler"])
    ap.add_argument("--epochs", type=int, default=C.DSSM_EPOCHS)
    ap.add_argument("--batch", type=int, default=C.DSSM_BATCH)
    ap.add_argument("--lr", type=float, default=C.DSSM_LR)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    C.set_seed(a.seed)
    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    by_id = {d["doc_id"]: d for d in corpus}
    train = C.read_jsonl(os.path.join(C.EVAL_DIR, "train_queries.jsonl"))
    pairs = [(r["query"], f"{by_id[r['gold_doc_id']]['title']}. {by_id[r['gold_doc_id']]['text']}")
             for r in train if r["gold_doc_id"] in by_id]
    print(f"training pairs: {len(pairs)}  backbone={a.backbone}  obj={a.objective} "
          f"unfreeze={a.unfreeze} pooling={a.pooling} seed={a.seed}")

    model = DSSM(a.backbone, C.DSSM_TEMP, a.pooling).to(DEVICE)
    n_train = set_trainable(model, a.unfreeze)
    tot = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train:,} / {tot:,}")
    tok = model.enc.tok
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")

    all_docs = [f"{d['title']}. {d['text']}" for d in corpus]
    rng = random.Random(a.seed)
    ce = nn.CrossEntropyLoss()
    # BCEWithLogits(sim/t, y) == BCE(sigmoid(sim/t), y) but is autocast-safe.
    bce = nn.BCEWithLogitsLoss()

    steps_total = a.epochs * (len(pairs) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=a.lr, total_steps=max(steps_total, 1), pct_start=0.1)

    t0, hist = time.time(), []
    model.train()
    for ep in range(a.epochs):
        rng.shuffle(pairs)
        losses = []
        for st in range(len(pairs) // a.batch):
            sub = pairs[st * a.batch:(st + 1) * a.batch]
            qs = [s[0] for s in sub]
            ds = [s[1] for s in sub]
            if a.objective == "pairwise":
                # original recipe: half positives, half random negatives
                lbl, ds2 = [], []
                for i, d in enumerate(ds):
                    if rng.random() < 0.5:
                        ds2.append(d); lbl.append(1.0)
                    else:
                        ds2.append(rng.choice(all_docs)); lbl.append(0.0)
                ds = ds2
                y = torch.tensor(lbl, dtype=torch.float32, device=DEVICE)
            x1 = tok(qs, padding=True, truncation=True, max_length=C.DSSM_MAXLEN,
                     return_tensors="pt").to(DEVICE)
            x2 = tok(ds, padding=True, truncation=True, max_length=C.DSSM_MAXLEN,
                     return_tensors="pt").to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                v1, v2 = model(x1, x2)
                if a.objective == "infonce":
                    logits = (v1 @ v2.t()) / model.t
                    tgt = torch.arange(logits.size(0), device=DEVICE)
                    loss = ce(logits.float(), tgt)
                else:
                    sim = (v1 * v2).sum(-1)
                    loss = bce(sim.float() / model.t, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        hist.append(float(np.mean(losses)))
        print(f"  epoch {ep}: loss={hist[-1]:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(a.out, exist_ok=True)
    model.enc.bert.save_pretrained(a.out)
    model.enc.tok.save_pretrained(a.out)
    C.dump({"backbone": a.backbone, "objective": a.objective, "unfreeze": a.unfreeze,
            "pooling": a.pooling, "epochs": a.epochs, "batch": a.batch, "lr": a.lr,
            "temperature": C.DSSM_TEMP, "seed": a.seed, "n_pairs": len(pairs),
            "trainable_params": n_train, "total_params": tot,
            "loss_per_epoch": hist, "train_seconds": round(time.time() - t0, 1)},
           os.path.join(a.out, "train_meta.json"))
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
