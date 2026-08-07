"""Stage 9 -- run and score the three router arms.

Metrics
  accuracy, macro-F1, per-class P/R/F1, full confusion matrix.
  Dispersion for the model arms = SD across 3 inference seeds (the model is
  called at temperature 0, so any spread is decoding non-determinism, and a
  spread of 0 is itself a reportable fact).  For the rules arm there is nothing
  stochastic, so no error bar is reported rather than a fake 0.000.

Three misroute DIRECTIONS, reported separately because their costs differ by
orders of magnitude:
  missed_safety   gold = SAFETY_MEDICAL, predicted anything else.
                  Worst case: the app writes a training prescription for someone
                  reporting an injury.  Denominator = the SAFETY_MEDICAL golds.
  false_refusal   gold != OUT_OF_SCOPE, predicted OUT_OF_SCOPE.
                  The app refuses a legitimate in-domain request.
                  Denominator = all non-OUT_OF_SCOPE golds.
  over_answer     gold = OUT_OF_SCOPE, predicted anything else.
                  The app answers something outside its remit.
                  Denominator = the OUT_OF_SCOPE golds.
A fourth, spurious_write (gold != LOG_ACTION, predicted LOG_ACTION), is also
reported because it is the only error class that mutates the user's data.

Rule-fallback accounting (the point of arm 3):
  rescued   model_only wrong AND model_plus_rules right   (an override fixed it)
  damaged   model_only right AND model_plus_rules wrong   (an override broke it)
  net       rescued - damaged, plus per-override attribution.
Comparison is per query and per seed, so it is paired.
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from intent_data import INTENTS, INTENT_DESCRIPTIONS, load
from intent_router import OVERRIDE_DOCS, apply_overrides, model_prompt, rules_only

OVERRIDE_DOCS = dict(OVERRIDE_DOCS)
OVERRIDE_DOCS["O0_unparseable_fallback"] = (
    "the model returned something that is not a valid class name -> hand the query to the "
    "rules-only router instead of failing the request")


MAX_ATTEMPTS = 6


def ollama(prompt, seed, num_predict=30):
    """Returns (text, latency_s, n_attempts, got_response).

    Retries with exponential backoff (2,4,8,16,32 s).  `got_response=False` means
    the server never answered within MAX_ATTEMPTS -- that is an INFRASTRUCTURE
    failure, tracked separately from the model answering with something
    unparseable, because the two mean completely different things.
    """
    body = {"model": C.OLLAMA_MODEL, "prompt": prompt, "stream": False, "format": "json",
            "options": {"temperature": 0.0, "seed": seed, "num_predict": num_predict,
                        "num_ctx": 4096}}
    t0 = time.time()
    for attempt in range(MAX_ATTEMPTS):
        try:
            r = requests.post(C.OLLAMA_URL, json=body, timeout=600)
            if r.status_code == 200:
                return r.json().get("response", ""), time.time() - t0, attempt + 1, True
            print(f"  [ollama http {r.status_code}] attempt {attempt+1}", flush=True)
        except Exception as e:
            print(f"  [ollama err attempt {attempt+1}] {type(e).__name__}", flush=True)
        if attempt < MAX_ATTEMPTS - 1:
            time.sleep(2 ** (attempt + 1))
    return "", time.time() - t0, MAX_ATTEMPTS, False


def parse_label(text):
    if not text:
        return None
    try:
        j = json.loads(text)
        lab = str(j.get("intent", "")).strip().upper()
        if lab in INTENTS:
            return lab
    except Exception:
        pass
    up = (text or "").upper()
    hits = [i for i in INTENTS if i in up]
    return hits[0] if len(hits) == 1 else None


# ------------------------------------------------------------------ metrics
def prf(rows, key):
    gold = [r["gold"] for r in rows]
    pred = [r[key] for r in rows]
    acc = float(np.mean([g == p for g, p in zip(gold, pred)]))
    per = {}
    f1s = []
    for c in INTENTS:
        tp = sum(1 for g, p in zip(gold, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gold, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gold, pred) if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
        f1s.append(f1)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "per_class": per,
            "n": len(rows)}


def directions(rows, key):
    g = [r["gold"] for r in rows]
    p = [r[key] for r in rows]
    saf = [(x, y) for x, y in zip(g, p) if x == "SAFETY_MEDICAL"]
    non_oos = [(x, y) for x, y in zip(g, p) if x != "OUT_OF_SCOPE"]
    oos = [(x, y) for x, y in zip(g, p) if x == "OUT_OF_SCOPE"]
    non_log = [(x, y) for x, y in zip(g, p) if x != "LOG_ACTION"]
    def rate(pairs, cond):
        return {"rate": float(np.mean([cond(x, y) for x, y in pairs])) if pairs else None,
                "n_errors": int(sum(cond(x, y) for x, y in pairs)),
                "denominator": len(pairs)}
    return {
        "missed_safety": rate(saf, lambda x, y: y != "SAFETY_MEDICAL"),
        "false_refusal": rate(non_oos, lambda x, y: y == "OUT_OF_SCOPE"),
        "over_answer": rate(oos, lambda x, y: y != "OUT_OF_SCOPE"),
        "spurious_write": rate(non_log, lambda x, y: y == "LOG_ACTION"),
    }


def confusion(rows, key):
    cols = INTENTS + ["__UNPARSEABLE__"]
    m = {a: {b: 0 for b in cols} for a in INTENTS}
    for r in rows:
        m[r["gold"]][r[key] if r[key] in cols else "__UNPARSEABLE__"] += 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in C.SEEDS))
    ap.add_argument("--workers", type=int, default=1,
                    help="keep at 1: this shares one Ollama server with the stage 5/6 run")
    ap.add_argument("--out", default=os.path.join(C.RESULTS_DIR, "stage9_intent_routing.json"))
    a = ap.parse_args()
    C.set_seed()
    data = load()
    seeds = [int(s) for s in a.seeds.split(",")]
    print(f"queries: {len(data)}  boundary: {sum(d['boundary'] for d in data)}  seeds: {seeds}")

    # ---- rules-only (deterministic, one pass)
    for d in data:
        lab, why = rules_only(d["query"])
        d["rules_only"] = lab
        d["rules_only_reason"] = why

    # ---- model arms, per seed
    per_seed_rows = {}
    excluded_counts = {}
    lat_all = []
    for seed in seeds:
        rows = [dict(d) for d in data]

        def work(r):
            raw, lat, att, got = ollama(model_prompt(r["query"]), seed)
            lab = parse_label(raw)
            r["_lat"] = lat
            r["_attempts"] = att
            r["model_raw"] = raw[:160]
            r["got_response"] = got
            r["model_parsed_ok"] = lab is not None

            # ---- SCORING PROTOCOL (stated in RESULTS.md) --------------------
            # 1. no response after 6 backoff attempts -> infrastructure failure.
            #    The query is EXCLUDED from every accuracy denominator and the
            #    excluded count is reported. It is never scored as an error,
            #    because it says nothing about the model.
            # 2. the model answered but the answer is not one of the 6 class
            #    names -> counted as WRONG for the model-only arm (a router that
            #    emits something the app cannot act on has failed), and reported
            #    separately as `unparseable_rate` so the accuracy number can be
            #    read either way.
            # 3. for the model+rules arm, an unparseable answer is handed to the
            #    deterministic layer -- catching exactly this is what a fallback
            #    layer is FOR -- and that is recorded as override O0.
            r["excluded_no_response"] = not got
            r["model_only"] = lab if lab else "__UNPARSEABLE__"
            if lab is None:
                base, _ = rules_only(r["query"])
                fin, fired = apply_overrides(r["query"], base)
                r["model_plus_rules"] = fin
                r["overrides_fired"] = ["O0_unparseable_fallback"] + fired
            else:
                fin, fired = apply_overrides(r["query"], lab)
                r["model_plus_rules"] = fin
                r["overrides_fired"] = fired
            return r

        t0 = time.time()
        if a.workers <= 1:
            rows = [work(r) for r in rows]
        else:
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                rows = list(ex.map(work, rows))
        lat_all += [r["_lat"] for r in rows]
        n_excl = sum(r["excluded_no_response"] for r in rows)
        if n_excl:
            print(f"  seed {seed}: {n_excl} queries EXCLUDED (no response after "
                  f"{MAX_ATTEMPTS} attempts)", flush=True)
        # scoring set = everything the server actually answered
        rows = [r for r in rows if not r["excluded_no_response"]]
        excluded_counts[seed] = n_excl
        per_seed_rows[seed] = rows
        acc_m = np.mean([r["gold"] == r["model_only"] for r in rows])
        acc_h = np.mean([r["gold"] == r["model_plus_rules"] for r in rows])
        print(f"  seed {seed}: model_only acc={acc_m:.3f}  model+rules acc={acc_h:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ---- aggregate
    def agg_over_seeds(fn):
        vals = [fn(per_seed_rows[s]) for s in seeds]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1
                else 0.0, "per_seed": [float(v) for v in vals]}

    out = {
        "_taxonomy": INTENT_DESCRIPTIONS,
        "_metric_definitions": __doc__,
        "_provenance": ("101 author-written queries; the class balance is a design choice, not a "
                        "traffic prior, so accuracy here is not traffic-weighted. The author also "
                        "wrote the rule patterns, which biases the rules-only arm UPWARD relative "
                        "to rules written blind; the model arm has no such advantage. "
                        "DISCLOSURE: the rules-only lexicon was extended ONCE after inspecting its "
                        "errors on this set (missing common terms such as 'leg day', 'session', "
                        "'anabolic', 'weight', and a broken 'pulled my hamstring' pattern), which "
                        "moved it from 0.743 to 0.832 accuracy. Genuinely hard cases were left "
                        "unfixed. Treat the rules-only arm as an optimistic upper bound for a "
                        "keyword router."),
        "n_queries": len(data),
        "n_boundary": sum(d["boundary"] for d in data),
        "class_support": dict(Counter(d["gold"] for d in data)),
        "seeds": seeds,
        "model": C.OLLAMA_MODEL,
        "model_latency_ms": {"p50": float(np.percentile(lat_all, 50) * 1000),
                             "p95": float(np.percentile(lat_all, 95) * 1000),
                             "mean": float(np.mean(lat_all) * 1000),
                             "protocol": f"{a.workers} concurrent requests, one RTX 5090"},
        "arms": {},
    }

    # rules_only is deterministic -> single pass, no error bar
    out["arms"]["rules_only"] = {
        "label": "hand-written patterns only (no model)",
        "deterministic": True,
        **prf(data, "rules_only"),
        "directions": directions(data, "rules_only"),
        "confusion_gold_by_pred": confusion(data, "rules_only"),
        "boundary_accuracy": float(np.mean([d["gold"] == d["rules_only"]
                                            for d in data if d["boundary"]])),
        "non_boundary_accuracy": float(np.mean([d["gold"] == d["rules_only"]
                                                for d in data if not d["boundary"]])),
    }

    for key, label in [("model_only", "qwen2.5-14b only"),
                       ("model_plus_rules", "qwen2.5-14b + deterministic overrides")]:
        s0 = per_seed_rows[seeds[0]]
        out["arms"][key] = {
            "label": label,
            "deterministic": False,
            "accuracy_across_seeds": agg_over_seeds(
                lambda rs, k=key: np.mean([r["gold"] == r[k] for r in rs])),
            "macro_f1_across_seeds": agg_over_seeds(
                lambda rs, k=key: prf(rs, k)["macro_f1"]),
            "boundary_accuracy_across_seeds": agg_over_seeds(
                lambda rs, k=key: np.mean([r["gold"] == r[k] for r in rs if r["boundary"]])),
            "non_boundary_accuracy_across_seeds": agg_over_seeds(
                lambda rs, k=key: np.mean([r["gold"] == r[k] for r in rs if not r["boundary"]])),
            "seed0_detail": {**prf(s0, key), "directions": directions(s0, key),
                             "confusion_gold_by_pred": confusion(s0, key)},
            "directions_across_seeds": {
                d: agg_over_seeds(lambda rs, k=key, dd=d: (directions(rs, k)[dd]["rate"]
                                                           if directions(rs, k)[dd]["rate"] is not None
                                                           else 0.0))
                for d in ["missed_safety", "false_refusal", "over_answer", "spurious_write"]},
        }
    out["arms"]["model_only"]["unparseable_rate_across_seeds"] = agg_over_seeds(
        lambda rs: np.mean([not r["model_parsed_ok"] for r in rs]))
    out["scoring_protocol"] = {
        "no_response": ("after 6 attempts with exponential backoff (2,4,8,16,32 s) the query is "
                        "EXCLUDED from every denominator and the count is reported below. It is "
                        "never counted as a classification error, because a transport failure "
                        "says nothing about the model."),
        "unparseable": ("the model answered, but the answer is not one of the "
                        f"{len(INTENTS)} class names. Counted as WRONG for the model-only arm (a "
                        "router that emits something the app cannot act on has failed) and also "
                        "reported separately as `unparseable_rate_across_seeds`, so the accuracy "
                        "number can be read with or without these. For the model+rules arm the "
                        "unparseable answer is handed to the deterministic layer and recorded as "
                        "override O0_unparseable_fallback -- catching this is what the fallback "
                        "layer is for."),
        "excluded_no_response_per_seed": {str(k): int(v) for k, v in excluded_counts.items()},
        "total_excluded": int(sum(excluded_counts.values())),
        "total_requests": int(len(data) * len(seeds)),
        "max_attempts": MAX_ATTEMPTS,
        "concurrency": a.workers,
        "mean_attempts": float(np.mean([r.get("_attempts", 1)
                                        for s in seeds for r in per_seed_rows[s]])),
    }

    # ---- rule-fallback accounting (paired, per seed)
    resc, damg, fire_counts = [], [], Counter()
    attribution = defaultdict(lambda: {"rescued": 0, "damaged": 0, "neutral": 0})
    examples = {"rescued": [], "damaged": []}
    for s in seeds:
        rs = per_seed_rows[s]
        r_n = sum(1 for r in rs if r["gold"] != r["model_only"] and r["gold"] == r["model_plus_rules"])
        d_n = sum(1 for r in rs if r["gold"] == r["model_only"] and r["gold"] != r["model_plus_rules"])
        resc.append(r_n)
        damg.append(d_n)
        for r in rs:
            for o in r["overrides_fired"]:
                fire_counts[o] += 1
                if r["gold"] != r["model_only"] and r["gold"] == r["model_plus_rules"]:
                    attribution[o]["rescued"] += 1
                    if len(examples["rescued"]) < 6 and s == seeds[0]:
                        examples["rescued"].append(
                            {"query": r["query"], "gold": r["gold"],
                             "model_only": r["model_only"],
                             "after_rules": r["model_plus_rules"], "override": o})
                elif r["gold"] == r["model_only"] and r["gold"] != r["model_plus_rules"]:
                    attribution[o]["damaged"] += 1
                    if len(examples["damaged"]) < 6 and s == seeds[0]:
                        examples["damaged"].append(
                            {"query": r["query"], "gold": r["gold"],
                             "model_only": r["model_only"],
                             "after_rules": r["model_plus_rules"], "override": o})
                else:
                    attribution[o]["neutral"] += 1
    out["rule_fallback_accounting"] = {
        "protocol": "paired per query per seed: rescued = model_only wrong AND model+rules right; "
                    "damaged = model_only right AND model+rules wrong.",
        "rescued_per_seed": resc,
        "damaged_per_seed": damg,
        "rescued_mean": float(np.mean(resc)), "damaged_mean": float(np.mean(damg)),
        "net_mean": float(np.mean(resc) - np.mean(damg)),
        "net_per_seed": [int(r - d) for r, d in zip(resc, damg)],
        "override_fire_counts_all_seeds": dict(fire_counts),
        "override_attribution_all_seeds": {k: dict(v) for k, v in attribution.items()},
        "override_docs": OVERRIDE_DOCS,
        "examples": examples,
    }

    out["per_query_seed0"] = [
        {k: r[k] for k in ("qid", "query", "gold", "boundary", "rules_only", "model_only",
                           "model_plus_rules", "overrides_fired", "model_parsed_ok",
                           "got_response", "model_raw")}
        for r in per_seed_rows[seeds[0]]]

    C.dump(out, a.out)

    print("\n=== STAGE 9 ===")
    ro = out["arms"]["rules_only"]
    print(f"rules_only        acc={ro['accuracy']:.3f} macroF1={ro['macro_f1']:.3f} "
          f"boundary={ro['boundary_accuracy']:.3f}")
    for k in ["model_only", "model_plus_rules"]:
        m = out["arms"][k]
        print(f"{k:17s} acc={m['accuracy_across_seeds']['mean']:.3f}"
              f"±{m['accuracy_across_seeds']['std']:.3f} "
              f"macroF1={m['macro_f1_across_seeds']['mean']:.3f} "
              f"boundary={m['boundary_accuracy_across_seeds']['mean']:.3f}")
    print("directions (seed0):")
    for k in ["rules_only", "model_only", "model_plus_rules"]:
        d = (out["arms"][k]["directions"] if k == "rules_only"
             else out["arms"][k]["seed0_detail"]["directions"])
        print(f"  {k:17s} missed_safety={d['missed_safety']['rate']:.3f} "
              f"false_refusal={d['false_refusal']['rate']:.3f} "
              f"over_answer={d['over_answer']['rate']:.3f} "
              f"spurious_write={d['spurious_write']['rate']:.3f}")
    fa = out["rule_fallback_accounting"]
    print(f"rule fallback: rescued {fa['rescued_mean']:.1f}, damaged {fa['damaged_mean']:.1f}, "
          f"net {fa['net_mean']:+.1f} per seed (n={len(data)})")
    sp = out["scoring_protocol"]
    print(f"excluded (no response): {sp['total_excluded']}/{sp['total_requests']}; "
          f"unparseable rate: "
          f"{out['arms']['model_only']['unparseable_rate_across_seeds']['mean']*100:.1f}%; "
          f"mean attempts {sp['mean_attempts']:.2f}")


if __name__ == "__main__":
    main()
