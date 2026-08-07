"""Stage 5 -- JSON Schema for the "today's plan" payload the app writes.

This is the actual contract between the LLM and the application: if the object
validates, the app can write it straight into the training log and the food
diary without any further parsing.
"""
MUSCLES = ["chest", "back", "shoulders", "quads", "hamstrings", "glutes",
           "calves", "biceps", "triceps", "core", "full_body", "cardio"]
EQUIPMENT = ["barbell", "dumbbell", "machine", "cable", "kettlebell",
             "resistance_band", "bodyweight", "pull_up_bar", "bench", "none"]
FOCUS = ["upper", "lower", "full_body", "push", "pull", "legs", "cardio", "rest"]
MEALS = ["breakfast", "lunch", "dinner", "snack", "pre_workout", "post_workout"]

PLAN_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "DailyFitnessPlan",
    "type": "object",
    "additionalProperties": False,
    "required": ["date", "workout", "nutrition"],
    "properties": {
        "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "workout": {
            "type": "object",
            "additionalProperties": False,
            "required": ["focus", "exercises"],
            "properties": {
                "focus": {"type": "string", "enum": FOCUS},
                "exercises": {
                    "type": "array", "minItems": 1, "maxItems": 12,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "primary_muscle", "equipment", "sets",
                                     "reps", "rpe", "rest_seconds"],
                        "properties": {
                            "name": {"type": "string", "minLength": 2, "maxLength": 80},
                            "primary_muscle": {"type": "string", "enum": MUSCLES},
                            "equipment": {"type": "string", "enum": EQUIPMENT},
                            "sets": {"type": "integer", "minimum": 1, "maximum": 10},
                            "reps": {"type": "integer", "minimum": 1, "maximum": 30},
                            "load_kg": {"type": ["number", "null"], "minimum": 0, "maximum": 500},
                            "rpe": {"type": "number", "minimum": 4, "maximum": 10},
                            "rest_seconds": {"type": "integer", "minimum": 0, "maximum": 600},
                        },
                    },
                },
            },
        },
        "nutrition": {
            "type": "object",
            "additionalProperties": False,
            "required": ["daily_targets", "meals"],
            "properties": {
                "daily_targets": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["calories_kcal", "protein_g", "carbs_g", "fat_g"],
                    "properties": {
                        "calories_kcal": {"type": "number", "minimum": 800, "maximum": 6000},
                        "protein_g": {"type": "number", "minimum": 20, "maximum": 400},
                        "carbs_g": {"type": "number", "minimum": 0, "maximum": 900},
                        "fat_g": {"type": "number", "minimum": 10, "maximum": 250},
                    },
                },
                "meals": {
                    "type": "array", "minItems": 1, "maxItems": 8,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["meal", "items"],
                        "properties": {
                            "meal": {"type": "string", "enum": MEALS},
                            "items": {
                                "type": "array", "minItems": 1, "maxItems": 10,
                                "items": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["food", "grams", "calories_kcal",
                                                 "protein_g", "carbs_g", "fat_g"],
                                    "properties": {
                                        "food": {"type": "string", "minLength": 2, "maxLength": 80},
                                        "grams": {"type": "number", "minimum": 1, "maximum": 1500},
                                        "calories_kcal": {"type": "number", "minimum": 0, "maximum": 3000},
                                        "protein_g": {"type": "number", "minimum": 0, "maximum": 300},
                                        "carbs_g": {"type": "number", "minimum": 0, "maximum": 400},
                                        "fat_g": {"type": "number", "minimum": 0, "maximum": 200},
                                    },
                                },
                            },
                        },
                    },
                },
            },
        },
        "notes": {"type": "string", "maxLength": 600},
    },
}

# Fields counted by the field-level completeness metric in stage 5.
REQUIRED_FIELD_PATHS = [
    "date", "workout.focus", "workout.exercises",
    "workout.exercises[].name", "workout.exercises[].primary_muscle",
    "workout.exercises[].equipment", "workout.exercises[].sets",
    "workout.exercises[].reps", "workout.exercises[].rpe",
    "workout.exercises[].rest_seconds",
    "nutrition.daily_targets.calories_kcal", "nutrition.daily_targets.protein_g",
    "nutrition.daily_targets.carbs_g", "nutrition.daily_targets.fat_g",
    "nutrition.meals", "nutrition.meals[].meal", "nutrition.meals[].items",
    "nutrition.meals[].items[].food", "nutrition.meals[].items[].grams",
    "nutrition.meals[].items[].calories_kcal", "nutrition.meals[].items[].protein_g",
    "nutrition.meals[].items[].carbs_g", "nutrition.meals[].items[].fat_g",
]


def field_completeness(obj):
    """Fraction of REQUIRED_FIELD_PATHS actually present (regardless of whether
    the whole object validates).  Array paths count as present only if EVERY
    element carries the field."""
    ok = 0
    for path in REQUIRED_FIELD_PATHS:
        try:
            ok += 1 if _present(obj, path.split(".")) else 0
        except Exception:
            pass
    return ok / len(REQUIRED_FIELD_PATHS)


def _present(node, parts):
    if not parts:
        return node is not None
    head, rest = parts[0], parts[1:]
    arr = head.endswith("[]")
    key = head[:-2] if arr else head
    if not isinstance(node, dict) or key not in node:
        return False
    val = node[key]
    if arr:
        if not isinstance(val, list) or not val:
            return False
        return all(_present(v, rest) if rest else v is not None for v in val)
    return _present(val, rest) if rest else val is not None
