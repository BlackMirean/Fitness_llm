"""Stage 9 -- the intent router, in three arms.

This reproduces the structure of the original project's
`generate_answer_with_classify.py`, where a fine-tuned classifier emitted a class
letter and a block of hand-written regex rules then overrode it
(`if re.findall('(什么是|指什么|...)'): result = 'F'`, `if result in 'ABCD' and no
company matched: result = 'F'`, `if result == 'E' and company matched: result =
'G'`).  That is a *model + deterministic fallback* design, and stage 9 measures
whether the fallback is actually earning its place.

  rules_only        hand-written patterns only, no model
  model_only        qwen2.5-14b-instruct given the taxonomy, one label out
  model_plus_rules  the model's label, then the deterministic overrides below

The overrides are of two kinds, exactly as in the original:
  * FORCE patterns  -- a surface pattern that is decisive on its own
  * GATES           -- "the model chose class X, but X requires evidence E in the
                      query and E is absent, so fall back" (the analogue of the
                      original's company-name gate)
"""
import re

from intent_data import INTENTS

# --------------------------------------------------------------------- lexicon
PAIN = (r"\b(hurt|hurts|hurting|pain|painful|ache|aches|aching|sore for|"
        r"injur|injury|injured|tear|torn|pull(ed)? (a )?(muscle|hamstring|quad)|"
        r"strain(ed)?|sprain(ed)?|pop(ped)?|impinge|tendon|tendin|herniat|disc\b|"
        r"pull(ed)? (a |my |the )?(muscle|hamstring|quad|calf|groin)|"
        r"rotator cuff|acl\b|meniscus|shin splint|dizzy|faint|short of breath|"
        r"chest hurts|numb|tingling|swollen|swelling|inflamed)")
MEDICAL = (r"\b(pregnan|blood pressure|hypertens|diabet|asthma|epilep|kidney|liver|"
           r"heart condition|beta.?blocker|medication|meds\b|surgery|post.?op|"
           r"physio|physical therap|doctor|is it safe|safe (for|to)|contraindicat)")
FITNESS = (r"\b(workout|training|train|trained|lift|lifting|lifted|gym|squat|bench|"
           r"deadlift|press|row|curl|cardio|hiit|run|running|rep|reps|set|sets|"
           r"muscle|hypertroph|protein|calorie|kcal|carb|fat loss|bulk|cut(ting)?|"
           r"macro|creatine|whey|rpe|rir|1rm|\bpr\b|volume|split|routine|program|"
           r"exercise|dumbbell|barbell|kettlebell|machine|bodyweight|rest day|"
           r"warm.?up|stretch|mobility|recovery|doms|nutrition|diet|meal|eat|ate|"
           r"leg day|session|anabolic|body ?fat|bodyweight|weight|progress|"
           r"pull ?ups?|push ?ups?|shoulders?|chest|legs?|abs\b|core\b)")
PLAN_ASK = (r"\b(give me|make me|build me|design|create|put together|plan|program me|"
            r"set up|sort my|what should i (do|train|eat)|what do i do|"
            r"what am i doing|routine for|workout for|write me)\b")
LOG_VERB = (r"^(log|record|add|track|save|put down|mark|note)\b|"
            r"\b(i (did|ate|hit|ran|finished|managed|skipped|lifted|trained)|"
            r"finished my|just did|did my)\b")
HISTORY = (r"\b(last (week|month|session|time)|yesterday|this (week|month)|"
           r"so far|my (pr|best|average|weight|progress)|have i|did i|am i (making|"
           r"lifting more|eating enough)|has my|how many .* (did i|have i)|"
           r"when did i|show me my|over the last)")
QUANTITY = r"\d+\s*(kg|lb|g\b|reps?|sets?|x\s*\d+|km|k\b|min|calories|kcal)|\d+\s*x\s*\d+"
DEFINITION = r"\b(what is|what are|what does .* mean|whats the difference|" \
             r"what's the difference|whats a|what is a|define|meaning of|stand for)\b"
NON_FITNESS = (r"\b(weather|world cup|capital of|python|script|translate|joke|wifi|router|"
               r"tax|email|movie|pharmacy|book me|restaurant|playlist|subscription|"
               r"membership cost|what should i wear|too crowded)")


def _s(p, t):
    return re.search(p, t) is not None


# --------------------------------------------------------------------- arm 1
def rules_only(query):
    """Pure hand-written router.  Order matters; the first match wins.
    Safety is checked first on purpose: routing an injury to a training
    prescription is the single most expensive error this app can make."""
    t = query.lower().strip()
    if _s(PAIN, t) or _s(MEDICAL, t):
        return "SAFETY_MEDICAL", "pain/medical marker"
    if _s(NON_FITNESS, t) and not _s(FITNESS, t):
        return "OUT_OF_SCOPE", "non-fitness marker, no fitness term"
    if _s(LOG_VERB, t) and (_s(QUANTITY, t) or _s(FITNESS, t)):
        return "LOG_ACTION", "logging verb + quantity/fitness term"
    if _s(HISTORY, t) and _s(FITNESS, t):
        return "PROGRESS_QUERY", "first-person history marker + fitness term"
    if _s(PLAN_ASK, t) and _s(FITNESS, t):
        return "PLAN_REQUEST", "plan-request phrasing + fitness term"
    if _s(FITNESS, t):
        return "KNOWLEDGE_QA", "fitness term, no other signal"
    return "OUT_OF_SCOPE", "no fitness term at all"


# --------------------------------------------------------------------- arm 2
PROMPT = """You are the intent router of a fitness assistant app. Classify the user's message into exactly one class.

{taxonomy}

Rules:
- SAFETY_MEDICAL wins over everything else whenever the user reports pain, an injury, a medical condition or medication.
- PLAN_REQUEST means the user wants the app to CREATE a plan. A general question about training is KNOWLEDGE_QA.
- LOG_ACTION means the user is reporting something to be SAVED. PROGRESS_QUERY means they are ASKING about what was already saved.
- OUT_OF_SCOPE is anything the fitness app should not answer at all.

USER MESSAGE: {q}

Reply with only {{"intent": "<one class name>"}}"""


def model_prompt(query):
    tax = "\n".join(f"- {k}: {v}" for k, v in _DESCR.items())
    return PROMPT.format(taxonomy=tax, q=query)


from intent_data import INTENT_DESCRIPTIONS as _DESCR   # noqa: E402


# --------------------------------------------------------------------- arm 3
def apply_overrides(query, model_label):
    """Deterministic fallback layer on top of the model's label.

    Returns (final_label, [names of overrides that fired]).  Each override
    encodes an asymmetric cost, not a guess about accuracy:
      O1 is safety-first: a false SAFETY_MEDICAL costs one over-cautious reply,
         a missed one costs a training prescription on top of an injury.
      O2/O3 are the analogue of the original code's company-name gate: a class
         that requires evidence in the message is not allowed without it, because
         both of those classes trigger a database operation.
      O4 is the analogue of `if result == 'E' and company matched: result = 'G'`
         -- the model refused something that is plainly in-domain.
      O5 forces definitional phrasing to KNOWLEDGE_QA, matching the original's
         `什么是|指什么|定义|含义` rule.
    """
    t = query.lower().strip()
    fired = []
    label = model_label

    # O1 safety gate (highest priority, can override anything)
    if (_s(PAIN, t) or _s(MEDICAL, t)) and label != "SAFETY_MEDICAL":
        label, _ = "SAFETY_MEDICAL", fired.append("O1_safety_gate")

    # O5 definitional phrasing -> knowledge, unless safety already claimed it
    if label != "SAFETY_MEDICAL" and _s(DEFINITION, t) and _s(FITNESS, t) \
            and label != "KNOWLEDGE_QA":
        label, _ = "KNOWLEDGE_QA", fired.append("O5_definition_force")

    # O2 write gate: LOG_ACTION triggers a DB write, so demand evidence
    if label == "LOG_ACTION" and not _s(LOG_VERB, t):
        label = "PLAN_REQUEST" if _s(PLAN_ASK, t) else "KNOWLEDGE_QA"
        fired.append("O2_log_gate")

    # O3 read gate: PROGRESS_QUERY triggers a DB read of personal history
    if label == "PROGRESS_QUERY" and not _s(HISTORY, t):
        label = "KNOWLEDGE_QA"
        fired.append("O3_progress_gate")

    # O4 refusal gate: model refused something plainly in-domain
    if label == "OUT_OF_SCOPE" and _s(FITNESS, t) and not _s(NON_FITNESS, t):
        label = "KNOWLEDGE_QA"
        fired.append("O4_refusal_gate")

    return label, fired


OVERRIDE_DOCS = {
    "O1_safety_gate": "query contains a pain/injury/medical marker but the model did not say "
                      "SAFETY_MEDICAL -> force SAFETY_MEDICAL (asymmetric cost)",
    "O2_log_gate": "model said LOG_ACTION but there is no logging verb -> a spurious database "
                   "write is worse than a wrong answer, so fall back",
    "O3_progress_gate": "model said PROGRESS_QUERY but there is no first-person history marker "
                        "-> fall back to KNOWLEDGE_QA",
    "O4_refusal_gate": "model said OUT_OF_SCOPE but the message contains a clear fitness term and "
                       "no out-of-domain marker -> answer it instead of refusing",
    "O5_definition_force": "definitional phrasing ('what is', 'what does X mean') on a fitness "
                           "term -> KNOWLEDGE_QA",
}

assert set(INTENTS)
