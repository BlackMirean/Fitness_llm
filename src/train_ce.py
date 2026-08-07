"""Stage 2 -- BERT cross-encoder reranker.

Keeps the original author's train_rank_model.py setup:
  * BertForSequenceClassification with 2 labels
  * selective unfreezing of `encoder.layer.11`, `pooler.dense`, `classifier`
    (this is the default; --unfreeze full is available for comparison)
  * BCEWithLogits over a 2-dim one-hot target, exactly as in the original

What changed: the negatives.  The original sampled negatives at random, which
on this corpus is trivially separable.  Here negatives are *mined* from the
top-50 of the first-stage retriever (excluding the gold), so the reranker is
trained on the distribution it will actually see at inference time.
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
from retrieval import DEVICE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=C.BERT_BASE)
    ap.add_argument("--negatives", required=True, help="jsonl produced by mine_negatives.py")
    ap.add_argument("--unfreeze", default="layer11", choices=["layer11", "last4", "full"])
    ap.add_argument("--epochs", type=int, default=C.CE_EPOCHS)
    ap.add_argument("--batch", type=int, default=C.CE_BATCH)
    ap.add_argument("--lr", type=float, default=C.CE_LR)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    C.set_seed(a.seed)
    from transformers import AutoTokenizer, BertForSequenceClassification
    tok = AutoTokenizer.from_pretrained(a.backbone)
    model = BertForSequenceClassification.from_pretrained(a.backbone, num_labels=2).to(DEVICE)

    n_train = 0
    for name, p in model.named_parameters():
        if a.unfreeze == "layer11":
            p.requires_grad = ("encoder.layer.11" in name or "pooler.dense" in name
                               or "classifier" in name)
        elif a.unfreeze == "last4":
            p.requires_grad = (any(f"encoder.layer.{i}." in name for i in (8, 9, 10, 11))
                               or "pooler.dense" in name or "classifier" in name)
        else:
            p.requires_grad = True
        n_train += p.numel() if p.requires_grad else 0
    tot = sum(p.numel() for p in model.parameters())
    print(f"trainable {n_train:,}/{tot:,}  unfreeze={a.unfreeze}")

    rows = C.read_jsonl(a.negatives)          # {"query","pos_text","neg_texts"}
    examples = []
    rng = random.Random(a.seed)
    for r in rows:
        examples.append((r["query"], r["pos_text"], 1))
        negs = r["neg_texts"][:]
        rng.shuffle(negs)
        for nt in negs[:C.CE_NEG_PER_POS]:
            examples.append((r["query"], nt, 0))
    rng.shuffle(examples)
    print(f"CE examples: {len(examples)} ({sum(1 for e in examples if e[2]==1)} pos)")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps = a.epochs * (len(examples) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(steps, 1),
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    lossf = nn.BCEWithLogitsLoss()

    t0, hist = time.time(), []
    model.train()
    for ep in range(a.epochs):
        rng.shuffle(examples)
        losses = []
        for st in range(len(examples) // a.batch):
            sub = examples[st * a.batch:(st + 1) * a.batch]
            b = tok([s[0] for s in sub], [s[1] for s in sub], padding=True, truncation=True,
                    max_length=C.CE_MAXLEN, return_tensors="pt").to(DEVICE)
            y = torch.zeros(len(sub), 2, device=DEVICE)
            for i, s in enumerate(sub):
                y[i, s[2]] = 1.0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                logits = model(**b).logits
                loss = lossf(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        hist.append(float(np.mean(losses)))
        print(f"  epoch {ep}: loss={hist[-1]:.4f} ({time.time()-t0:.0f}s)", flush=True)

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    C.dump({"backbone": a.backbone, "unfreeze": a.unfreeze, "epochs": a.epochs,
            "batch": a.batch, "lr": a.lr, "seed": a.seed, "maxlen": C.CE_MAXLEN,
            "neg_per_pos": C.CE_NEG_PER_POS, "n_examples": len(examples),
            "trainable_params": n_train, "total_params": tot,
            "loss_per_epoch": hist, "train_seconds": round(time.time() - t0, 1)},
           os.path.join(a.out, "train_meta.json"))
    print("saved ->", a.out)


if __name__ == "__main__":
    main()
