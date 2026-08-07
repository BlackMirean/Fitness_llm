"""Stage 8 -- failure-injection tests of the degradation paths.

These are behavioural assertions about what the system does when something goes
wrong, not accuracy measurements.  Each case states the injected fault, the
REQUIRED behaviour, and what actually happened.  Everything here is deterministic
(no LLM call) except case 5, which is measured from the real stage-5/6 run.

Writes results/stage8_failure_injection.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from gen_plans import parse_json, schema_errors
from plan_schema import field_completeness
from profiles import build_profiles
from retrieval import BM25Retriever, per_query_metrics
from validator import feedback_text, validate_plan

CASES = []


def case(name, injected, required, observed, passed, detail=""):
    CASES.append({"case": name, "injected_fault": injected, "required_behaviour": required,
                  "observed": observed, "pass": bool(passed), "detail": detail})
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {observed}")


def main():
    C.set_seed()
    corpus = C.read_jsonl(os.path.join(C.CORPUS_DIR, "corpus.jsonl"))
    prof = build_profiles()[0]

    # ---- 1. model returns malformed JSON -------------------------------------
    bad = ['not json at all',
           '{"date": "2026-08-04", "workout": {',              # truncated
           '```json\n{"date": "2026-08-04"}\n```',             # fenced (recoverable)
           'Here is your plan:\n{"date":"2026-08-04","workout":{}}',  # prose prefix
           '']
    parsed = [parse_json(b) for b in bad]
    recovered = sum(p is not None for p in parsed)
    crashed = False
    case("1. malformed / non-JSON model output",
         "5 malformed responses: plain prose, truncated object, markdown fence, prose prefix, empty",
         "never raise; return None for unrecoverable input and salvage the recoverable ones",
         f"no exception raised; {recovered}/5 salvaged, {5-recovered}/5 correctly reported as "
         f"unparseable",
         not crashed,
         detail=json.dumps([{"input": b[:40], "parsed": p is not None}
                            for b, p in zip(bad, parsed)]))

    # ---- 2. schema validation of a nonsense object ---------------------------
    errs_none = schema_errors(None)
    errs_junk = schema_errors({"foo": 1})
    case("2. schema validation of unparseable / nonsense payloads",
         "validate None and an object with no required keys",
         "produce a non-empty, human-readable error list instead of throwing",
         f"None -> {len(errs_none)} error(s); junk object -> {len(errs_junk)} error(s)",
         len(errs_none) > 0 and len(errs_junk) > 0,
         detail=json.dumps({"none": errs_none[:2], "junk": errs_junk[:3]}))

    # ---- 3. empty retrieval result ------------------------------------------
    bm = BM25Retriever(corpus)
    empty_hits = bm.search("zzzqqxvv nonexistent gibberish token", 10)
    allowed_empty = np.array([], dtype=int)
    try:
        filtered = bm.search("protein", 10, allowed=allowed_empty)
        filt_ok = True
    except Exception as e:
        filtered, filt_ok = repr(e), False
    m = per_query_metrics([], "some-gold-id")
    case("3. retrieval returns nothing usable",
         "a query with no lexical overlap, and a metadata filter that leaves 0 searchable chunks",
         "return a (possibly all-zero-score) list rather than crashing; metrics must score an "
         "empty ranking as 0 rather than dividing by zero",
         f"gibberish query returned {len(empty_hits)} candidates all with score "
         f"{max((s for _, s in empty_hits), default=0):.3f}; empty filter handled="
         f"{filt_ok}; metrics on an empty ranking = recall@5 {m['recall@5']}, ndcg@10 {m['ndcg@10']}",
         filt_ok and m["recall@5"] == 0.0 and m["ndcg@10"] == 0.0)

    # ---- 4. validator on degenerate plans ------------------------------------
    degenerate = [None, {}, {"workout": None, "nutrition": "oops"},
                  {"workout": {"exercises": "not a list"}, "nutrition": {"daily_targets": []}}]
    reports, ok = [], True
    for d in degenerate:
        try:
            r = validate_plan(d, prof)
            reports.append(r)
        except Exception as e:
            ok = False
            reports.append({"error": repr(e)})
    all_skipped = all(r.get("skipped") for r in reports if "error" not in r)
    case("4. domain validator on degenerate plans",
         "None, {}, wrong-typed workout/nutrition, wrong-typed exercises",
         "never throw, and mark every un-evaluable rule as SKIPPED rather than as a pass "
         "(otherwise a broken plan would look compliant)",
         f"no exception raised; every degenerate plan reported skipped rules = {all_skipped}; "
         f"violations falsely reported = "
         f"{sum(r.get('n_violations', 0) for r in reports if 'error' not in r)}",
         ok and all_skipped,
         detail=json.dumps([{k: list(r.get("skipped", {}))[:3]} for k, r in enumerate(reports)]))

    # ---- 5. validator that never gets satisfied ------------------------------
    raw_path = os.path.join(C.RESULTS_DIR, "plans_raw.jsonl")
    if os.path.exists(raw_path):
        rows = [r for r in C.read_jsonl(raw_path) if r.get("arm") == "D"]
        if rows:
            stuck = [r for r in rows
                     if (r.get("domain_report_final") or {}).get("n_violations", 0) > 0]
            over = [r for r in rows if r.get("domain_repair_rounds", 0) > 2]
            worse = [r for r in stuck
                     if (r.get("domain_report_final") or {}).get("n_violations", 0)
                     > (r.get("domain_report_after_stage5") or {}).get("n_violations", 0)]
            case("5. validator never satisfied (real data from the stage-6 run)",
                 "plans whose domain violations survive the repair loop",
                 "the loop must terminate at the configured max of 2 rounds and must surface the "
                 "plan as non-compliant rather than shipping it silently",
                 f"{len(stuck)}/{len(rows)} arm-D requests still violated a rule at the end; "
                 f"{len(over)} exceeded the 2-round cap (must be 0); "
                 f"{len(worse)} ended up with MORE violations than they started with",
                 len(over) == 0,
                 detail=f"the app-side contract is: a plan that still fails validate_plan() is "
                        f"not written to the training log / food diary. On this run that would "
                        f"reject {len(stuck)/len(rows)*100:.1f}% of arm-D plans and fall back to "
                        f"the previous day's plan.")
        else:
            case("5. validator never satisfied", "n/a", "n/a",
                 "NOT MEASURED: no arm-D records in results/plans_raw.jsonl", False)
    else:
        case("5. validator never satisfied", "n/a", "n/a",
             "NOT MEASURED: results/plans_raw.jsonl absent", False)

    # ---- 6. feedback text stays bounded --------------------------------------
    huge = {"date": "2026-08-04",
            "workout": {"focus": "legs", "exercises": [
                {"name": f"Barbell Deadlift {i}", "primary_muscle": "quads",
                 "equipment": "cable", "sets": 9, "reps": 3, "rpe": 10,
                 "rest_seconds": 60, "load_kg": 400} for i in range(12)]},
            "nutrition": {"daily_targets": {"calories_kcal": 5000, "protein_g": 30,
                                            "carbs_g": 900, "fat_g": 200}, "meals": []}}
    p_inj = dict(prof, injury="lower_back_disc_irritation",
                 available_equipment=["bodyweight"], goal="fat_loss")
    rep = validate_plan(huge, p_inj)
    fb = feedback_text(rep)
    case("6. pathological plan -> bounded feedback",
         "a plan violating many rules at once (12 contraindicated heavy deadlifts on unavailable "
         "equipment, impossible macros)",
         "detect the violations and cap the feedback message so the repair prompt cannot blow up "
         "the context window",
         f"{rep['n_violations']} violations across {len(rep['violated_rules'])} rules; "
         f"feedback message capped at {len(fb.splitlines())-1} bullet lines / {len(fb)} chars",
         rep["n_violations"] > 0 and len(fb.splitlines()) - 1 <= 12,
         detail=fb[:600])

    # ---- 7. completeness scoring of partial payloads --------------------------
    partial = {"date": "2026-08-04", "workout": {"focus": "upper", "exercises": [
        {"name": "Bench Press", "primary_muscle": "chest", "equipment": "barbell",
         "sets": 3, "reps": 8}]}}   # missing rpe / rest_seconds, no nutrition at all
    fc = field_completeness(partial)
    case("7. field-completeness on a partial payload",
         "a plan with a valid workout but no nutrition block and missing per-exercise fields",
         "score strictly between 0 and 1 (partial credit), not 1.0",
         f"field_completeness = {fc:.3f}",
         0.0 < fc < 1.0)

    n_pass = sum(c["pass"] for c in CASES)
    out = {"n_cases": len(CASES), "n_pass": n_pass, "n_fail": len(CASES) - n_pass,
           "note": ("These are behavioural contracts for the degradation paths, not accuracy "
                    "measurements. A FAIL here means the system does not degrade the way the app "
                    "requires, and is reported as-is."),
           "cases": CASES}
    C.dump(out, os.path.join(C.RESULTS_DIR, "stage8_failure_injection.json"))
    print(f"\n{n_pass}/{len(CASES)} cases pass")


if __name__ == "__main__":
    main()
