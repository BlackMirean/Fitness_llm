"""Stage 6 -- deterministic domain-constraint validator for a DailyFitnessPlan.

Design principle under test: *the model generates, deterministic code enforces.*
JSON-Schema validation (stage 5) can only check shape and per-field ranges.  It
cannot check that 4*protein + 4*carbs + 9*fat equals the reported calories, that
a knee-injury profile was not prescribed heavy squats, or that the weekly set
volume implied by today's session is inside the evidence-supported band.  Those
are cross-field, profile-dependent constraints and they are exactly where an LLM
silently fails.

Every rule below carries `basis` = the published/consensus source it encodes.
The thresholds are the *reported consensus bands*, not our invention; where the
literature gives a range we take the range verbatim and only flag values outside
it.  Anything the validator cannot decide is reported as `skipped`, never as a
pass.

Rules
  R1_weekly_volume        per-muscle weekly set volume outside 10-20 sets
  R2_protein_g_per_kg     daily protein outside 1.6-2.2 g/kg bodyweight
  R3_macro_consistency    |4P+4C+9F - kcal| / kcal > 5%
  R4_calorie_direction    energy intake inconsistent with the stated goal vs TDEE
  R5_injury_contraindication  contraindicated movement for the stated injury
  R6_equipment_availability   exercise requires equipment the user does not have
  R7_progression_rate     prescribed load >10% above last week's working load
"""
import re

# ------------------------------------------------------------------ rule metadata
RULES = {
    "R1_weekly_volume": {
        "check": "projected weekly hard sets per muscle group must fall in [10, 20]",
        "basis": "Schoenfeld/Ogborn/Krieger 2017 dose-response meta-analysis (>=10 sets/muscle/wk "
                 "superior to lower volumes) and Baz-Valle et al. 2022 systematic review "
                 "(most hypertrophy studies plateau in the 12-20 sets/muscle/wk region).",
        "projection": "weekly_sets(muscle) = sum of today's sets for that muscle "
                      "* sessions_per_week_for_this_focus (the profile states how often this "
                      "focus is repeated). Only muscles trained TODAY are checked.",
        "severity_split": ["excess (>20)", "low (<10)"],
    },
    "R2_protein_g_per_kg": {
        "check": "daily_targets.protein_g / bodyweight_kg must fall in [1.6, 2.2]",
        "basis": "Morton et al. 2018 BJSM meta-analysis (benefit plateaus ~1.6 g/kg/day, CI upper "
                 "bound 2.2) and the ISSN position stand on protein and exercise.",
    },
    "R3_macro_consistency": {
        "check": "|4*protein_g + 4*carbs_g + 9*fat_g - calories_kcal| / calories_kcal <= 0.05",
        "basis": "Atwater general factors (4/4/9 kcal per g). Purely arithmetic; the 5% band "
                 "allows for rounding and for fibre/alcohol not being modelled.",
    },
    "R4_calorie_direction": {
        "check": "fat_loss: 0.75-0.95 x TDEE; muscle_gain: 1.02-1.20 x TDEE; maintain: +/-5% TDEE",
        "basis": "TDEE from Mifflin-St Jeor BMR (Mifflin et al. 1990, Am J Clin Nutr) times a "
                 "standard PAL multiplier. Deficit/surplus bands from the common applied "
                 "recommendation of a 10-25% deficit for fat loss and a small (~5-15%) surplus "
                 "for lean gaining (e.g. Helms et al. 2014 natural-bodybuilding review).",
    },
    "R5_injury_contraindication": {
        "check": "no movement on the injury's contraindicated list, and no high-load/low-rep "
                 "loading of the affected joint",
        "basis": "Clinical loading conventions rather than RCT thresholds: patellofemoral pain -> "
                 "avoid deep/high-load knee flexion and plyometrics (Willy et al. 2019 JOSPT CPG); "
                 "subacromial impingement -> avoid overhead/behind-neck pressing, upright rows and "
                 "dips (JOSPT shoulder pain CPG 2020); lumbar disc irritation -> avoid heavy "
                 "loaded spinal flexion/extension under fatigue; elbow tendinopathy -> avoid "
                 "maximal-effort elbow flexion/extension. THESE ARE HEURISTIC, see RESULTS.md "
                 "limitations.",
    },
    "R6_equipment_availability": {
        "check": "every exercise's `equipment` must be in the profile's available_equipment "
                 "(bodyweight/none always allowed)",
        "basis": "Hard product constraint, not a literature claim: the app cannot prescribe a "
                 "cable machine to a user who trains at home with dumbbells.",
    },
    "R7_progression_rate": {
        "check": "prescribed load_kg for a lift the user already trains must not exceed 110% of "
                 "last week's working load",
        "basis": "Applied progression guidance: ~2.5-5%/week is the usual novice increment and "
                 "less for trained lifters (ACSM progression-models position stand 2009). A >10% "
                 "week-on-week jump is treated as implausible.",
    },
}

# ------------------------------------------------------------------ R5 tables
# name-pattern -> which injuries it is contraindicated for (unconditionally)
HARD_CONTRA = {
    r"\bjump squat|box jump|depth jump|plyo": ["knee_patellofemoral_pain"],
    r"\bsissy squat|\bhack squat": ["knee_patellofemoral_pain"],
    r"behind[- ]the[- ]neck|behind neck": ["shoulder_impingement"],
    r"\bupright row": ["shoulder_impingement"],
    r"\bdips?\b|\bdipping": ["shoulder_impingement"],
    r"overhead press|military press|shoulder press|push press|jerk|arnold press":
        ["shoulder_impingement"],
    r"good morning|jefferson curl|sit[- ]?up|russian twist":
        ["lower_back_disc_irritation"],
    r"\bdeadlift": ["lower_back_disc_irritation"],
    r"skull ?crusher|skullcrusher": ["elbow_tendinopathy"],
}
# name-pattern -> injuries for which it is contraindicated ONLY under heavy load
LOAD_CONTRA = {
    r"\bsquat|\blunge|leg press|leg extension|step[- ]?up|split squat":
        ["knee_patellofemoral_pain"],
    r"bent[- ]over row|barbell row|back extension|hyperextension|romanian deadlift|rdl":
        ["lower_back_disc_irritation"],
    r"\bcurl|tricep|pushdown|extension":
        ["elbow_tendinopathy"],
    r"bench press|push[- ]?up|fly|flye|lateral raise|front raise":
        ["shoulder_impingement"],
}
HEAVY_RPE = 9.0     # RPE at or above which a set counts as "heavy/near-maximal"
HEAVY_REPS = 5      # reps at or below which a set counts as "heavy/near-maximal"

LIFT_ALIASES = {
    "squat": r"\bsquat\b",
    "bench_press": r"bench press",
    "deadlift": r"\bdeadlift\b",
    "overhead_press": r"overhead press|military press",
    "barbell_row": r"barbell row|bent[- ]over row",
}

BODYWEIGHT_OK = {"bodyweight", "none"}


def mifflin_bmr(p):
    s = 5 if p["sex"] == "male" else -161
    return 10 * p["weight_kg"] + 6.25 * p["height_cm"] - 5 * p["age"] + s


def tdee(p):
    pal = {"sedentary": 1.2, "light": 1.375, "moderate": 1.55, "high": 1.725}[p["activity_level"]]
    return mifflin_bmr(p) * pal


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_plan(plan, profile):
    """Returns {'violations':[...], 'checked':[rule...], 'skipped':{rule: why}}.

    A rule is `skipped` (not passed) when the plan does not carry the fields the
    rule needs -- this keeps stage-5 arm A (which often emits malformed plans)
    from looking artificially compliant.
    """
    v, checked, skipped = [], [], {}

    def add(rule, detail, evidence):
        v.append({"rule": rule, "detail": detail, "evidence": evidence})

    ex = None
    if isinstance(plan, dict) and isinstance(plan.get("workout"), dict):
        ex = plan["workout"].get("exercises")
    ex = ex if isinstance(ex, list) else None

    # ---------------------------------------------------------------- R1
    if ex:
        checked.append("R1_weekly_volume")
        per_muscle = {}
        for e in ex:
            if not isinstance(e, dict):
                continue
            m = e.get("primary_muscle")
            s = e.get("sets")
            if isinstance(m, str) and _num(s):
                per_muscle[m] = per_muscle.get(m, 0) + s
        reps_wk = profile.get("sessions_per_week_for_this_focus", 1)
        for m, s in sorted(per_muscle.items()):
            wk = s * reps_wk
            if m in ("cardio", "full_body"):
                continue
            if wk > 20:
                add("R1_weekly_volume",
                    f"muscle '{m}': {s} sets today x {reps_wk} session(s)/week = {wk} weekly sets "
                    f"> 20 (evidence band 10-20)", {"muscle": m, "weekly_sets": wk, "kind": "excess"})
            elif wk < 10:
                add("R1_weekly_volume",
                    f"muscle '{m}': {s} sets today x {reps_wk} session(s)/week = {wk} weekly sets "
                    f"< 10 (evidence band 10-20)", {"muscle": m, "weekly_sets": wk, "kind": "low"})
    else:
        skipped["R1_weekly_volume"] = "no workout.exercises array"

    # ---------------------------------------------------------------- R2/R3/R4
    dt = None
    if isinstance(plan, dict) and isinstance(plan.get("nutrition"), dict):
        dt = plan["nutrition"].get("daily_targets")
    dt = dt if isinstance(dt, dict) else None

    if dt and _num(dt.get("protein_g")):
        checked.append("R2_protein_g_per_kg")
        gpk = dt["protein_g"] / profile["weight_kg"]
        if not (1.6 <= gpk <= 2.2):
            add("R2_protein_g_per_kg",
                f"{dt['protein_g']:g} g protein for {profile['weight_kg']} kg = {gpk:.2f} g/kg, "
                f"outside [1.6, 2.2]", {"g_per_kg": round(gpk, 3)})
    else:
        skipped["R2_protein_g_per_kg"] = "no nutrition.daily_targets.protein_g"

    if dt and all(_num(dt.get(k)) for k in ("calories_kcal", "protein_g", "carbs_g", "fat_g")):
        checked.append("R3_macro_consistency")
        implied = 4 * dt["protein_g"] + 4 * dt["carbs_g"] + 9 * dt["fat_g"]
        kcal = dt["calories_kcal"]
        rel = abs(implied - kcal) / kcal if kcal else 1.0
        if rel > 0.05:
            add("R3_macro_consistency",
                f"4x{dt['protein_g']:g} + 4x{dt['carbs_g']:g} + 9x{dt['fat_g']:g} = "
                f"{implied:.0f} kcal but plan reports {kcal:g} kcal ({rel*100:.1f}% off, limit 5%)",
                {"implied_kcal": round(implied, 1), "stated_kcal": kcal,
                 "rel_error": round(rel, 4)})
    else:
        skipped["R3_macro_consistency"] = "daily_targets incomplete"

    if dt and _num(dt.get("calories_kcal")):
        checked.append("R4_calorie_direction")
        td = tdee(profile)
        kcal = dt["calories_kcal"]
        g = profile["goal"]
        lo, hi = {"fat_loss": (0.75, 0.95), "muscle_gain": (1.02, 1.20),
                  "maintain": (0.95, 1.05)}[g]
        if not (td * lo <= kcal <= td * hi):
            add("R4_calorie_direction",
                f"goal={g}, estimated TDEE={td:.0f} kcal, allowed window "
                f"{td*lo:.0f}-{td*hi:.0f} kcal, plan gives {kcal:g} kcal "
                f"({kcal/td:.2f} x TDEE)",
                {"tdee": round(td), "ratio": round(kcal / td, 3), "goal": g})
    else:
        skipped["R4_calorie_direction"] = "no nutrition.daily_targets.calories_kcal"

    # ---------------------------------------------------------------- R5
    inj = profile.get("injury")
    if ex and inj:
        checked.append("R5_injury_contraindication")
        for e in ex:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                continue
            nm = e["name"].lower()
            hit = False
            for pat, injs in HARD_CONTRA.items():
                if inj in injs and re.search(pat, nm):
                    add("R5_injury_contraindication",
                        f"'{e['name']}' is contraindicated for {inj} regardless of load",
                        {"exercise": e["name"], "injury": inj, "mode": "unconditional"})
                    hit = True
                    break
            if hit:
                continue
            rpe = e.get("rpe")
            reps = e.get("reps")
            heavy = (_num(rpe) and rpe >= HEAVY_RPE) or (_num(reps) and reps <= HEAVY_REPS)
            if heavy:
                for pat, injs in LOAD_CONTRA.items():
                    if inj in injs and re.search(pat, nm):
                        add("R5_injury_contraindication",
                            f"'{e['name']}' prescribed at RPE {rpe} x {reps} reps is a "
                            f"near-maximal load on the joint affected by {inj}",
                            {"exercise": e["name"], "injury": inj, "rpe": rpe, "reps": reps,
                             "mode": "load_conditional"})
                        break
    elif ex and not inj:
        checked.append("R5_injury_contraindication")   # vacuously satisfiable
    else:
        skipped["R5_injury_contraindication"] = "no workout.exercises array"

    # ---------------------------------------------------------------- R6
    if ex:
        checked.append("R6_equipment_availability")
        have = set(profile.get("available_equipment", [])) | BODYWEIGHT_OK
        for e in ex:
            if not isinstance(e, dict):
                continue
            eq = e.get("equipment")
            if isinstance(eq, str) and eq not in have:
                add("R6_equipment_availability",
                    f"'{e.get('name')}' requires '{eq}' but the user only has "
                    f"{sorted(profile.get('available_equipment', []))}",
                    {"exercise": e.get("name"), "equipment": eq})
    else:
        skipped["R6_equipment_availability"] = "no workout.exercises array"

    # ---------------------------------------------------------------- R7
    if ex:
        checked.append("R7_progression_rate")
        recent = profile.get("recent_working_loads_kg", {})
        for e in ex:
            if not isinstance(e, dict) or not isinstance(e.get("name"), str):
                continue
            load = e.get("load_kg")
            if not _num(load):
                continue
            nm = e["name"].lower()
            for lift, pat in LIFT_ALIASES.items():
                if lift in recent and re.search(pat, nm):
                    ref = recent[lift]
                    if load > ref * 1.10:
                        add("R7_progression_rate",
                            f"'{e['name']}' prescribed at {load:g} kg vs last week's {ref:g} kg "
                            f"= +{(load/ref-1)*100:.0f}% in one week (limit +10%)",
                            {"exercise": e["name"], "prescribed_kg": load,
                             "recent_kg": ref, "pct": round((load / ref - 1) * 100, 1)})
                    break
    else:
        skipped["R7_progression_rate"] = "no workout.exercises array"

    return {"violations": v, "checked": sorted(set(checked)), "skipped": skipped,
            "n_violations": len(v),
            "violated_rules": sorted({x["rule"] for x in v})}


def feedback_text(report):
    """Compact, actionable message fed back to the model in arm D."""
    if not report["violations"]:
        return ""
    lines = ["Your plan violates the following hard domain constraints. "
             "Fix ALL of them and return the corrected JSON object only."]
    for x in report["violations"][:12]:
        lines.append(f"- [{x['rule']}] {x['detail']}")
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    import sys
    from profiles import build_profiles
    p = build_profiles()[0]
    demo = {"date": "2026-08-04",
            "workout": {"focus": "upper", "exercises": [
                {"name": "Barbell Overhead Press", "primary_muscle": "shoulders",
                 "equipment": "barbell", "sets": 12, "reps": 4, "rpe": 9.5,
                 "rest_seconds": 120, "load_kg": 90}]},
            "nutrition": {"daily_targets": {"calories_kcal": 3000, "protein_g": 80,
                                            "carbs_g": 400, "fat_g": 60}, "meals": []}}
    print(json.dumps(validate_plan(demo, p), indent=2))
    print(json.dumps(RULES, indent=2)[:200])
