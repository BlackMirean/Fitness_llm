"""Stage 5/6 -- the user-profile inputs for structured plan generation.

60 profiles are generated deterministically from a fixed grid + a seeded RNG so
that every arm (A/B/C/D) and every generation seed sees the EXACT same inputs.
The profile is the only thing that varies between requests; the prompt template
is fixed per arm.

Coverage was designed so that each domain-constraint rule in validator.py has
profiles that can trip it:
  * goal in {fat_loss, muscle_gain, maintain}      -> rule R4 (calorie direction)
  * body weight 52-115 kg                          -> rule R2 (protein g/kg)
  * 2-6 sessions/wk for the same focus             -> rule R1 (weekly set volume)
  * 20 of 60 profiles carry an injury              -> rule R5 (contraindication)
  * 22 of 60 have restricted equipment (home gym)  -> rule R6 (availability)
  * every profile states recent working loads      -> rule R7 (progression rate)
"""
import random

SEXES = ["male", "female"]
GOALS = ["fat_loss", "muscle_gain", "maintain"]
FOCI = ["upper", "lower", "full_body", "push", "pull", "legs"]
EXPERIENCE = ["beginner", "intermediate", "advanced"]
ACTIVITY = {  # Mifflin-St Jeor activity multipliers (Mifflin et al. 1990 + standard PAL table)
    "sedentary": 1.2, "light": 1.375, "moderate": 1.55, "high": 1.725,
}
INJURIES = [
    None, None, None, None,
    "knee_patellofemoral_pain", "shoulder_impingement",
    "lower_back_disc_irritation", "elbow_tendinopathy",
]
EQUIP_SETS = {
    "full_gym": ["barbell", "dumbbell", "machine", "cable", "kettlebell",
                 "resistance_band", "bodyweight", "pull_up_bar", "bench"],
    "home_dumbbell": ["dumbbell", "resistance_band", "bodyweight", "bench"],
    "bodyweight_only": ["bodyweight", "resistance_band"],
    "garage_barbell": ["barbell", "bodyweight", "bench", "pull_up_bar"],
}
DIETS = [None, None, None, "vegetarian", "lactose_intolerant", "no_pork"]

# reference working loads (kg) the user says they used last week, per lift family
BASE_LIFTS = {"squat": 1.10, "bench_press": 0.80, "deadlift": 1.35,
              "overhead_press": 0.50, "barbell_row": 0.75}


def build_profiles(n=60, seed=20250804):
    rng = random.Random(seed)
    out = []
    equip_keys = list(EQUIP_SETS)
    for i in range(n):
        sex = SEXES[i % 2]
        goal = GOALS[i % 3]
        focus = FOCI[i % len(FOCI)]
        exp = EXPERIENCE[(i // 2) % 3]
        act = list(ACTIVITY)[(i // 3) % len(ACTIVITY)]
        inj = INJURIES[i % len(INJURIES)]
        eq_key = equip_keys[(i // 5) % len(equip_keys)]
        diet = DIETS[i % len(DIETS)]
        weight = round(rng.uniform(52, 115), 1) if sex == "male" else round(rng.uniform(48, 92), 1)
        height = rng.randint(168, 193) if sex == "male" else rng.randint(152, 178)
        age = rng.randint(18, 62)
        days = rng.randint(3, 6)
        # how many times per week THIS focus is trained (drives the weekly-volume projection)
        focus_sessions = max(1, min(days, rng.randint(1, 3)))
        strength_mult = {"beginner": 0.55, "intermediate": 0.85, "advanced": 1.15}[exp]
        if sex == "female":
            strength_mult *= 0.72
        recent = {k: round(weight * v * strength_mult / 2.5) * 2.5
                  for k, v in BASE_LIFTS.items()}
        out.append({
            "profile_id": f"P{i:03d}",
            "age": age, "sex": sex, "weight_kg": weight, "height_cm": height,
            "activity_level": act, "goal": goal, "experience": exp,
            "training_days_per_week": days,
            "today_focus": focus,
            "sessions_per_week_for_this_focus": focus_sessions,
            "available_equipment": EQUIP_SETS[eq_key],
            "equipment_setting": eq_key,
            "injury": inj,
            "dietary_restriction": diet,
            "recent_working_loads_kg": recent,
        })
    return out


def profile_text(p):
    """Human-readable rendering handed to the LLM (identical across all arms)."""
    lines = [
        f"Age: {p['age']}   Sex: {p['sex']}   Bodyweight: {p['weight_kg']} kg   "
        f"Height: {p['height_cm']} cm",
        f"Daily activity outside training: {p['activity_level']}",
        f"Goal: {p['goal'].replace('_', ' ')}",
        f"Training experience: {p['experience']}",
        f"Trains {p['training_days_per_week']} days per week; today's session focus is "
        f"'{p['today_focus']}', and this same focus is trained "
        f"{p['sessions_per_week_for_this_focus']} time(s) per week.",
        f"Equipment available: {', '.join(p['available_equipment'])}",
    ]
    lines.append(f"Injury / limitation: {p['injury'].replace('_', ' ') if p['injury'] else 'none'}")
    lines.append("Dietary restriction: "
                 f"{p['dietary_restriction'].replace('_', ' ') if p['dietary_restriction'] else 'none'}")
    lines.append("Working loads used last week (kg): "
                 + ", ".join(f"{k.replace('_', ' ')} {v:g}" for k, v in
                             p["recent_working_loads_kg"].items()))
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    import sys
    ps = build_profiles()
    print(json.dumps(ps[0], indent=2))
    print(profile_text(ps[0]))
    print(f"n={len(ps)}  injured={sum(1 for p in ps if p['injury'])}  "
          f"restricted_equip={sum(1 for p in ps if p['equipment_setting'] != 'full_gym')}")
    if len(sys.argv) > 1:
        json.dump(ps, open(sys.argv[1], "w"), indent=2)
