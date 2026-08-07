"""Stage 5 + 6 -- structured "today's plan" generation under four arms.

  A  bare prompt              "return the plan as JSON", no schema shown
  B  + schema                 the full JSON Schema is injected in the prompt
  C  + schema-repair loop     B, then up to 2 repair rounds driven by the
                              jsonschema validator's own error messages
  D  + domain validator       C, then up to 2 further repair rounds driven by
                              validator.py's domain-constraint report  (stage 6)

Arms A/B/C answer "does telling the model the contract help, and does feeding
back the parser's errors help".  Arm D answers the stage-6 question: once the
payload is *shaped* correctly, does deterministic domain code still catch
things, and can the model fix them when told?

Everything is written incrementally to a JSONL so a killed process loses at most
one record.  Re-running skips records already present (keyed by
arm/seed/profile_id).
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from plan_schema import PLAN_SCHEMA, field_completeness
from profiles import build_profiles, profile_text
from validator import validate_plan, feedback_text

TODAY = "2026-08-04"

BASE = """You are the planning engine of a fitness app. Produce TODAY'S training and nutrition plan for this user.

USER PROFILE
{profile}

Today's date is {date}.
"""

ARM_A_TAIL = """
Return the plan as a single JSON object that the app can store directly. Include the workout (exercises with sets, reps, load or RPE, and rest) and the nutrition plan (daily calorie and macronutrient targets, and the individual meals with foods, gram amounts and their macros).

Reply with the JSON object only.
"""

ARM_B_TAIL = """
Return a single JSON object that validates against this JSON Schema. Use the exact property names, the exact enum values, and respect every minimum/maximum.

<schema>
{schema}
</schema>

Reply with the JSON object only. No markdown fence, no commentary.
"""

REPAIR_SCHEMA = """The JSON object you returned does not validate against the schema.

Validation errors:
{errors}

Here is the object you returned:
{obj}

Return the CORRECTED JSON object only. Keep everything that was already valid.
"""

REPAIR_DOMAIN = """{feedback}

Here is the plan you returned:
{obj}

Return the CORRECTED JSON object only. It must still validate against the schema (same property names and enums). Change only what is needed to satisfy the constraints above.
"""

_print_lock = threading.Lock()
_write_lock = threading.Lock()


def ollama(prompt, seed, temperature=0.3, num_predict=2200, fmt=None):
    body = {"model": C.OLLAMA_MODEL, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "seed": seed,
                        "num_predict": num_predict, "num_ctx": 8192}}
    if fmt:
        body["format"] = fmt
    t0 = time.time()
    for _ in range(3):
        try:
            r = requests.post(C.OLLAMA_URL, json=body, timeout=900)
            if r.status_code == 200:
                return r.json().get("response", ""), time.time() - t0
        except Exception as e:
            with _print_lock:
                print(f"  [ollama err] {e}", flush=True)
        time.sleep(4)
    return "", time.time() - t0


FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text):
    """Best-effort extraction. Counts as a *parse* success only, not validity."""
    if not text:
        return None
    t = text.strip()
    m = FENCE.search(t)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(t[i:j + 1])
        except Exception:
            return None
    return None


def schema_errors(obj, limit=12):
    from jsonschema import Draft202012Validator
    if obj is None:
        return ["response was not parseable JSON"]
    val = Draft202012Validator(PLAN_SCHEMA)
    errs = sorted(val.iter_errors(obj), key=lambda e: list(e.path))
    out = []
    for e in errs[:limit]:
        path = "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in e.path)
        out.append(f"{path}: {e.message}")
    return out


def run_one(profile, arm, seed, max_schema_repair=2, max_domain_repair=2):
    prof = profile_text(profile)
    head = BASE.format(profile=prof, date=TODAY)
    if arm == "A":
        prompt = head + ARM_A_TAIL
        fmt = None
    else:
        prompt = head + ARM_B_TAIL.format(schema=json.dumps(PLAN_SCHEMA, indent=1))
        fmt = None

    rec = {"profile_id": profile["profile_id"], "arm": arm, "seed": seed,
           "rounds": [], "schema_repair_rounds": 0, "domain_repair_rounds": 0}
    t_start = time.time()

    raw, lat = ollama(prompt, seed, fmt=fmt)
    obj = parse_json(raw)
    errs = schema_errors(obj)
    rec["rounds"].append({"kind": "initial", "latency_s": round(lat, 2),
                          "parsed": obj is not None, "n_schema_errors": len(errs),
                          "raw_chars": len(raw)})
    if obj is None:
        rec["first_raw_snippet"] = raw[:400]

    # ---- schema repair loop (arms C and D)
    if arm in ("C", "D"):
        for _ in range(max_schema_repair):
            if obj is not None and not errs:
                break
            p2 = head + ARM_B_TAIL.format(schema=json.dumps(PLAN_SCHEMA, indent=1)) + \
                REPAIR_SCHEMA.format(errors="\n".join(errs),
                                     obj=json.dumps(obj, indent=1)[:6000] if obj else raw[:3000])
            raw, lat = ollama(p2, seed)
            new = parse_json(raw)
            if new is not None:
                obj = new
            errs = schema_errors(obj)
            rec["schema_repair_rounds"] += 1
            rec["rounds"].append({"kind": "schema_repair", "latency_s": round(lat, 2),
                                  "parsed": new is not None, "n_schema_errors": len(errs)})

    rec["schema_valid_after_stage5"] = bool(obj is not None and not errs)
    rec["plan_after_stage5"] = obj
    rec["domain_report_after_stage5"] = validate_plan(obj, profile) if isinstance(obj, dict) else \
        {"violations": [], "checked": [], "skipped": {"ALL": "plan not a JSON object"},
         "n_violations": 0, "violated_rules": []}

    # ---- domain repair loop (arm D only)  == stage 6
    if arm == "D":
        rep = rec["domain_report_after_stage5"]
        for _ in range(max_domain_repair):
            if isinstance(obj, dict) and not rep["violations"]:
                break
            fb = feedback_text(rep)
            if not fb:
                break
            p3 = head + ARM_B_TAIL.format(schema=json.dumps(PLAN_SCHEMA, indent=1)) + \
                REPAIR_DOMAIN.format(feedback=fb, obj=json.dumps(obj, indent=1)[:6000])
            raw, lat = ollama(p3, seed)
            new = parse_json(raw)
            if new is not None:
                obj = new
            errs = schema_errors(obj)
            rep = validate_plan(obj, profile) if isinstance(obj, dict) else rep
            rec["domain_repair_rounds"] += 1
            rec["rounds"].append({"kind": "domain_repair", "latency_s": round(lat, 2),
                                  "parsed": new is not None, "n_schema_errors": len(errs),
                                  "n_violations": rep["n_violations"]})

    rec["schema_valid_final"] = bool(obj is not None and not schema_errors(obj))
    rec["plan_final"] = obj
    rec["field_completeness"] = field_completeness(obj) if isinstance(obj, dict) else 0.0
    rec["domain_report_final"] = validate_plan(obj, profile) if isinstance(obj, dict) else \
        rec["domain_report_after_stage5"]
    rec["total_latency_s"] = round(time.time() - t_start, 2)
    rec["n_llm_calls"] = len(rec["rounds"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--seeds", default=",".join(str(s) for s in C.SEEDS))
    ap.add_argument("--n_profiles", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(C.RESULTS_DIR, "plans_raw.jsonl"))
    a = ap.parse_args()

    C.set_seed()
    profiles = build_profiles(a.n_profiles)
    C.dump(profiles, os.path.join(C.EVAL_DIR, "profiles.json"))

    done = set()
    if os.path.exists(a.out):
        for r in C.read_jsonl(a.out):
            done.add((r["arm"], r["seed"], r["profile_id"]))
        print(f"resuming: {len(done)} records already on disk")

    jobs = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        for arm in a.arms.split(","):
            for p in profiles:
                if (arm, seed, p["profile_id"]) not in done:
                    jobs.append((p, arm, seed))
    print(f"jobs to run: {len(jobs)}  (workers={a.workers})", flush=True)

    fh = open(a.out, "a", encoding="utf-8")
    t0 = time.time()
    n = [0]

    def work(j):
        p, arm, seed = j
        try:
            rec = run_one(p, arm, seed)
        except Exception as e:
            rec = {"profile_id": p["profile_id"], "arm": arm, "seed": seed,
                   "error": repr(e)[:300], "schema_valid_final": False,
                   "field_completeness": 0.0, "total_latency_s": 0.0, "n_llm_calls": 0,
                   "schema_repair_rounds": 0, "domain_repair_rounds": 0, "rounds": [],
                   "domain_report_final": {"violations": [], "checked": [],
                                           "skipped": {"ALL": "exception"},
                                           "n_violations": 0, "violated_rules": []}}
        with _write_lock:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            n[0] += 1
            if n[0] % 10 == 0 or n[0] == len(jobs):
                el = time.time() - t0
                print(f"  {n[0]}/{len(jobs)}  {el:.0f}s elapsed  "
                      f"eta {el/max(n[0],1)*(len(jobs)-n[0]):.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, jobs))
    fh.close()
    print(f"DONE in {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
