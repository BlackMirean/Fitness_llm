"""Stage 5 + 6 aggregation.

Reads results/plans_raw.jsonl and produces
  results/stage5_structured_output.json   schema validity / completeness / repair / latency
  results/stage6_constraints.json         constraint violation rates by rule and overall
  results/stage6_examples.json            one real example per rule (profile + offending
                                          fragment + the validator's own message)

Metric definitions (these are the "口径" quoted in RESULTS.md)
  schema_valid_rate      fraction of requests whose FINAL object validates against
                         PLAN_SCHEMA under jsonschema Draft 2020-12.  Arm A/B have no
                         repair loop so final == first response.
  field_completeness     mean over requests of the fraction of the 24 REQUIRED_FIELD_PATHS
                         present in the final object (array paths require EVERY element to
                         carry the field).  Malformed/unparseable -> 0.0.
  repair_rounds          mean number of *extra* LLM calls spent on repair (schema loop for
                         arm C/D, domain loop for arm D).  Arms A/B are 0 by construction.
  latency_s              wall time for the whole request including every repair round,
                         measured with 8 concurrent requests against one Ollama server on
                         one RTX 5090 -- so these are THROUGHPUT-mode latencies, not
                         single-request latencies.  Reported P50/P95.
  violation_rate_plan    fraction of plans with >=1 violation of a rule, counted only over
                         plans where the rule was CHECKABLE (the validator reports `skipped`
                         when required fields are absent; a skipped rule is never counted as
                         a pass).  `checkable_rate` is reported alongside so arm A's low
                         raw violation count cannot be mistaken for compliance.
  violations_per_plan    mean number of individual violation instances per plan.

Dispersion: mean +- standard deviation ACROSS THE 3 GENERATION SEEDS (each seed is a full
pass over all 60 profiles).  This is the honest unit of replication here: the profiles are
fixed, the sampling is what varies.
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
from validator import RULES

ARMS = ["A", "B", "C", "D"]
ARM_LABEL = {
    "A": "A bare prompt (no schema)",
    "B": "B + JSON Schema in prompt",
    "C": "C + schema-error repair loop (<=2)",
    "D": "D + domain-validator repair loop (<=2)  [stage 6]",
}


def ms(v):
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "n": len(v)}


def pct(v):
    a = np.asarray(v, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "mean": float(a.mean()), "n": int(a.size)}


def main():
    path = os.path.join(C.RESULTS_DIR, "plans_raw.jsonl")
    rows = C.read_jsonl(path)
    print(f"records: {len(rows)}")
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["seed"])].append(r)
    seeds = sorted({r["seed"] for r in rows})

    # ------------------------------------------------------------ stage 5
    stage5 = {"_metric_definitions": __doc__, "arms": {}}
    for arm in ARMS:
        per_seed = {"schema_valid_rate": [], "field_completeness": [],
                    "parse_rate": [], "repair_rounds": [], "llm_calls": [],
                    "schema_valid_before_domain_loop": []}
        lat_all, calls_all = [], []
        n_tot = 0
        for s in seeds:
            rs = by.get((arm, s), [])
            if not rs:
                continue
            n_tot += len(rs)
            per_seed["schema_valid_rate"].append(np.mean([r.get("schema_valid_final", False) for r in rs]))
            per_seed["schema_valid_before_domain_loop"].append(
                np.mean([r.get("schema_valid_after_stage5", r.get("schema_valid_final", False)) for r in rs]))
            per_seed["field_completeness"].append(np.mean([r.get("field_completeness", 0.0) for r in rs]))
            per_seed["parse_rate"].append(np.mean(
                [bool(r.get("rounds") and r["rounds"][0].get("parsed")) for r in rs]))
            per_seed["repair_rounds"].append(np.mean(
                [r.get("schema_repair_rounds", 0) + r.get("domain_repair_rounds", 0) for r in rs]))
            per_seed["llm_calls"].append(np.mean([r.get("n_llm_calls", 0) for r in rs]))
            lat_all += [r.get("total_latency_s", 0.0) for r in rs]
            calls_all += [r.get("n_llm_calls", 0) for r in rs]
        if n_tot == 0:
            continue
        stage5["arms"][arm] = {
            "label": ARM_LABEL[arm], "n_requests": n_tot, "n_seeds": len(per_seed["schema_valid_rate"]),
            "n_profiles_per_seed": n_tot // max(len(per_seed["schema_valid_rate"]), 1),
            **{k: ms(v) for k, v in per_seed.items()},
            "latency_s": pct(lat_all),
            "per_seed_schema_valid_rate": [round(float(x), 4) for x in per_seed["schema_valid_rate"]],
        }
    C.dump(stage5, os.path.join(C.RESULTS_DIR, "stage5_structured_output.json"))

    # ------------------------------------------------------------ stage 6
    rule_names = list(RULES)
    stage6 = {"_rule_definitions": RULES, "_metric_definitions": stage5["_metric_definitions"],
              "arms": {}}
    for arm in ARMS:
        agg = {"overall_violation_rate_plan": [], "overall_violations_per_plan": [],
               "usable_and_compliant_rate": [],
               "overall_violation_rate_excl_R1_low": [],
               "R1_excess_rate": [], "R1_low_rate": []}
        rule_rate = {r: [] for r in rule_names}
        rule_checkable = {r: [] for r in rule_names}
        rule_instances = {r: [] for r in rule_names}
        for s in seeds:
            rs = by.get((arm, s), [])
            if not rs:
                continue
            reps = [r.get("domain_report_final") or {} for r in rs]
            agg["overall_violation_rate_plan"].append(
                np.mean([1.0 if rep.get("n_violations", 0) > 0 else 0.0 for rep in reps]))
            agg["overall_violations_per_plan"].append(
                np.mean([rep.get("n_violations", 0) for rep in reps]))
            agg["usable_and_compliant_rate"].append(np.mean(
                [1.0 if (r.get("schema_valid_final") and
                         (r.get("domain_report_final") or {}).get("n_violations", 0) == 0)
                 else 0.0 for r in rs]))

            # R1 fires for BOTH "more than 20 weekly sets" (over-prescription, a real
            # error) and "fewer than 10" (under-dosing, which a plan MAY legitimately
            # compensate for on the other training days).  They are separated here so
            # the headline number is not silently driven by the weaker sub-rule.
            def _kind(rep, kind):
                return any(x["rule"] == "R1_weekly_volume"
                           and x.get("evidence", {}).get("kind") == kind
                           for x in rep.get("violations", []))
            agg["R1_excess_rate"].append(np.mean([1.0 if _kind(r, "excess") else 0.0 for r in reps]))
            agg["R1_low_rate"].append(np.mean([1.0 if _kind(r, "low") else 0.0 for r in reps]))
            agg["overall_violation_rate_excl_R1_low"].append(np.mean(
                [1.0 if any(not (x["rule"] == "R1_weekly_volume"
                                 and x.get("evidence", {}).get("kind") == "low")
                            for x in rep.get("violations", [])) else 0.0 for rep in reps]))
            for rn in rule_names:
                checkable = [rep for rep in reps if rn in (rep.get("checked") or [])]
                rule_checkable[rn].append(len(checkable) / len(reps))
                if checkable:
                    rule_rate[rn].append(np.mean(
                        [1.0 if rn in (rep.get("violated_rules") or []) else 0.0
                         for rep in checkable]))
                    rule_instances[rn].append(np.mean(
                        [sum(1 for x in rep.get("violations", []) if x["rule"] == rn)
                         for rep in checkable]))
        if not agg["overall_violation_rate_plan"]:
            continue
        stage6["arms"][arm] = {
            "label": ARM_LABEL[arm],
            **{k: ms(v) for k, v in agg.items()},
            "by_rule": {rn: {"violation_rate_among_checkable": ms(rule_rate[rn]) if rule_rate[rn] else None,
                             "checkable_rate": ms(rule_checkable[rn]),
                             "instances_per_checkable_plan": ms(rule_instances[rn]) if rule_instances[rn] else None}
                        for rn in rule_names},
        }

    # arm D before/after the domain loop = the cleanest "validator adds what" measurement
    before, after = {rn: [] for rn in rule_names}, {rn: [] for rn in rule_names}
    ov_before, ov_after = [], []
    ovx_before, ovx_after = [], []
    for s in seeds:
        rs = by.get(("D", s), [])
        if not rs:
            continue
        b = [r.get("domain_report_after_stage5") or {} for r in rs]
        a = [r.get("domain_report_final") or {} for r in rs]
        ov_before.append(np.mean([1.0 if x.get("n_violations", 0) > 0 else 0.0 for x in b]))
        ov_after.append(np.mean([1.0 if x.get("n_violations", 0) > 0 else 0.0 for x in a]))

        def _excl(reps):
            return np.mean([1.0 if any(not (x["rule"] == "R1_weekly_volume"
                                            and x.get("evidence", {}).get("kind") == "low")
                                       for x in rep.get("violations", [])) else 0.0
                            for rep in reps])
        ovx_before.append(_excl(b))
        ovx_after.append(_excl(a))
        for rn in rule_names:
            cb = [x for x in b if rn in (x.get("checked") or [])]
            ca = [x for x in a if rn in (x.get("checked") or [])]
            if cb:
                before[rn].append(np.mean([1.0 if rn in (x.get("violated_rules") or []) else 0.0 for x in cb]))
            if ca:
                after[rn].append(np.mean([1.0 if rn in (x.get("violated_rules") or []) else 0.0 for x in ca]))
    stage6["arm_D_before_vs_after_domain_loop"] = {
        "overall_violation_rate_plan": {"before": ms(ov_before) if ov_before else None,
                                        "after": ms(ov_after) if ov_after else None},
        "overall_violation_rate_excl_R1_low": {"before": ms(ovx_before) if ovx_before else None,
                                               "after": ms(ovx_after) if ovx_after else None},
        "by_rule": {rn: {"before": ms(before[rn]) if before[rn] else None,
                         "after": ms(after[rn]) if after[rn] else None}
                    for rn in rule_names},
        "note": ("'before' = the plan right after the stage-5 schema-repair loop (i.e. what arm C "
                 "would have shipped); 'after' = the same request once the deterministic "
                 "validator's report was fed back for at most 2 more rounds. Same request, same "
                 "seed, so this is a paired comparison."),
    }
    C.dump(stage6, os.path.join(C.RESULTS_DIR, "stage6_constraints.json"))

    # ------------------------------------------------------------ examples
    profiles = {p["profile_id"]: p for p in json.load(open(os.path.join(C.EVAL_DIR, "profiles.json")))}
    examples = {}
    for r in rows:
        rep = r.get("domain_report_after_stage5") or {}
        for v in rep.get("violations", []):
            rn = v["rule"]
            if rn in examples:
                continue
            plan = r.get("plan_after_stage5")
            frag = None
            ev = v.get("evidence", {})
            if isinstance(plan, dict):
                if "exercise" in ev and isinstance(plan.get("workout"), dict):
                    frag = next((e for e in plan["workout"].get("exercises", [])
                                 if isinstance(e, dict) and e.get("name") == ev["exercise"]), None)
                elif "muscle" in ev and isinstance(plan.get("workout"), dict):
                    frag = [e for e in plan["workout"].get("exercises", [])
                            if isinstance(e, dict) and e.get("primary_muscle") == ev["muscle"]]
                elif isinstance(plan.get("nutrition"), dict):
                    frag = plan["nutrition"].get("daily_targets")
            examples[rn] = {
                "rule": rn, "rule_check": RULES[rn]["check"], "rule_basis": RULES[rn]["basis"],
                "arm": r["arm"], "seed": r["seed"], "profile_id": r["profile_id"],
                "profile": profiles.get(r["profile_id"]),
                "offending_fragment": frag,
                "validator_message": v["detail"], "validator_evidence": ev,
            }
    C.dump({"n_rules_with_example": len(examples), "missing_examples":
            [r for r in rule_names if r not in examples], "examples": examples},
           os.path.join(C.RESULTS_DIR, "stage6_examples.json"))

    # ------------------------------------------------------------ console summary
    print("\n=== STAGE 5 ===")
    for arm in ARMS:
        a = stage5["arms"].get(arm)
        if a:
            print(f"{arm}: schema_valid={a['schema_valid_rate']['mean']:.3f}+-{a['schema_valid_rate']['std']:.3f} "
                  f"field_compl={a['field_completeness']['mean']:.3f} "
                  f"repair={a['repair_rounds']['mean']:.2f} "
                  f"lat_p50={a['latency_s']['p50']:.1f}s p95={a['latency_s']['p95']:.1f}s n={a['n_requests']}")
    print("\n=== STAGE 6 (overall plan-level violation rate) ===")
    for arm in ARMS:
        a = stage6["arms"].get(arm)
        if a:
            print(f"{arm}: viol_rate={a['overall_violation_rate_plan']['mean']:.3f}"
                  f" (excl R1-low {a['overall_violation_rate_excl_R1_low']['mean']:.3f})"
                  f"+-{a['overall_violation_rate_plan']['std']:.3f} "
                  f"viol/plan={a['overall_violations_per_plan']['mean']:.2f} "
                  f"usable&compliant={a['usable_and_compliant_rate']['mean']:.3f}")
    print("\n=== STAGE 6 arm D before -> after domain loop, by rule ===")
    for rn in rule_names:
        d = stage6["arm_D_before_vs_after_domain_loop"]["by_rule"][rn]
        if d["before"] and d["after"]:
            print(f"  {rn}: {d['before']['mean']*100:.1f}% -> {d['after']['mean']*100:.1f}%")


if __name__ == "__main__":
    main()
