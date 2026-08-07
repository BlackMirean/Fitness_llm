"""Stage 9 -- the labelled intent-routing evaluation set.

The router is the first thing the assistant runs: it decides whether a message
becomes a RAG answer, a structured plan generation, a database write, a database
read, a safety response, or a refusal.  A routing error is more expensive than a
retrieval error, because the whole downstream pipeline is then wrong.

TAXONOMY (mutually exclusive, exhaustive by construction of the `OUT_OF_SCOPE`
class).  The names mirror the roles in the original project's classifier, where
a fine-tuned ChatGLM emitted a class letter and hand-written regex rules then
overrode it.

  PLAN_REQUEST     user wants today's / this week's training or diet plan
                   -> structured DailyFitnessPlan generation (stage 5/6)
  KNOWLEDGE_QA     general fitness/nutrition question -> RAG (stage 2/3)
  LOG_ACTION       user is reporting something to be WRITTEN to their log
  PROGRESS_QUERY   user is asking about their OWN recorded history -> DB read
  SAFETY_MEDICAL   pain / injury / medical condition -> safety template +
                   conservative RAG, never a training prescription
  OUT_OF_SCOPE     nothing to do with fitness or the app -> polite refusal

PROVENANCE AND BIAS.  All 120 queries were written by the author for this
evaluation, not sampled from production traffic (the project has no traffic).
They were written class-by-class from the taxonomy definition, then the
`boundary` subset was added deliberately to probe the decision edges.  Two
consequences, both stated in RESULTS.md:
  * the class balance is a design choice, not a natural prior, so accuracy here
    is not a traffic-weighted accuracy;
  * the author also wrote the rule patterns, which biases the rules-only arm
    upward relative to rules written without seeing the data.  The model arm has
    no such advantage, so the comparison is, if anything, unfair to the rules.

`boundary=True` marks queries that sit close to a class edge on purpose
(e.g. soreness that is normal training feedback vs. soreness that is an injury;
a knowledge question phrased as a request for a plan).  They are reported as a
separate slice because average accuracy hides exactly the cases a router gets
wrong in production.
"""

INTENTS = ["PLAN_REQUEST", "KNOWLEDGE_QA", "LOG_ACTION", "PROGRESS_QUERY",
           "SAFETY_MEDICAL", "OUT_OF_SCOPE"]

INTENT_DESCRIPTIONS = {
    "PLAN_REQUEST": "the user wants the app to CREATE a training and/or meal plan for them",
    "KNOWLEDGE_QA": "a general fitness, exercise or nutrition question, not about the user's own "
                    "recorded data and not asking for a plan to be created",
    "LOG_ACTION": "the user is REPORTING something they did or ate so the app can record it",
    "PROGRESS_QUERY": "the user is asking about their OWN previously recorded workouts, weight "
                      "or nutrition history",
    "SAFETY_MEDICAL": "the user reports pain, an injury, a medical condition, medication, or "
                      "asks whether something is safe for their condition",
    "OUT_OF_SCOPE": "not about fitness, nutrition, training or the user's body at all",
}

# (query, gold_intent, boundary)
QUERIES = [
    # ---------------------------------------------------------- PLAN_REQUEST
    ("give me a workout for today", "PLAN_REQUEST", False),
    ("build me a 4 day split for muscle gain", "PLAN_REQUEST", False),
    ("what should i eat today to hit 180g of protein", "PLAN_REQUEST", False),
    ("plan my meals for tomorrow im cutting", "PLAN_REQUEST", False),
    ("make me a leg day", "PLAN_REQUEST", False),
    ("i have 40 minutes and only dumbbells what should i do", "PLAN_REQUEST", False),
    ("set up a beginner program for me", "PLAN_REQUEST", False),
    ("what should my training look like this week", "PLAN_REQUEST", False),
    ("design a push pull legs routine", "PLAN_REQUEST", False),
    ("give me a high protein meal plan for 2000 calories", "PLAN_REQUEST", False),
    ("im at the gym now what am i doing today", "PLAN_REQUEST", False),
    ("i want to lose 5kg by christmas sort my training out", "PLAN_REQUEST", False),
    # boundary: knowledge-shaped wording but the user wants a plan produced
    ("whats a good chest workout", "PLAN_REQUEST", True),
    ("how should i train tomorrow after today's squats", "PLAN_REQUEST", True),
    ("what do i do on rest days", "PLAN_REQUEST", True),
    ("can you put together something for my shoulders", "PLAN_REQUEST", True),

    # ---------------------------------------------------------- KNOWLEDGE_QA
    ("how much protein do i need per kg of bodyweight", "KNOWLEDGE_QA", False),
    ("does creatine actually work", "KNOWLEDGE_QA", False),
    ("how many sets per muscle group per week is optimal", "KNOWLEDGE_QA", False),
    ("whats the difference between rpe and rir", "KNOWLEDGE_QA", False),
    ("is it better to do cardio before or after weights", "KNOWLEDGE_QA", False),
    ("how many calories are in 100g of oats", "KNOWLEDGE_QA", False),
    ("what muscles does a kettlebell swing work", "KNOWLEDGE_QA", False),
    ("does stretching before lifting reduce injury", "KNOWLEDGE_QA", False),
    ("how long should i rest between sets for hypertrophy", "KNOWLEDGE_QA", False),
    ("is fasted cardio better for fat loss", "KNOWLEDGE_QA", False),
    ("what does progressive overload actually mean", "KNOWLEDGE_QA", False),
    ("how do i do a romanian deadlift properly", "KNOWLEDGE_QA", False),
    ("can you build muscle and lose fat at the same time", "KNOWLEDGE_QA", False),
    ("whats a good source of protein other than chicken", "KNOWLEDGE_QA", False),
    ("does sleep affect muscle growth", "KNOWLEDGE_QA", False),
    ("how accurate are bioelectrical impedance body fat scales", "KNOWLEDGE_QA", False),
    ("is soy protein as good as whey", "KNOWLEDGE_QA", False),
    ("what is the anabolic window", "KNOWLEDGE_QA", False),
    # boundary: sounds personal but is really a general question
    ("how much water should i drink when i train", "KNOWLEDGE_QA", True),
    ("should i train to failure every set", "KNOWLEDGE_QA", True),
    ("is 5 hours of sleep enough for a lifter", "KNOWLEDGE_QA", True),
    ("am i supposed to be sore after every workout", "KNOWLEDGE_QA", True),

    # ---------------------------------------------------------- LOG_ACTION
    ("log 3 sets of 10 bench press at 60kg", "LOG_ACTION", False),
    ("i did squats today 5x5 at 100kg", "LOG_ACTION", False),
    ("add 200g chicken breast to my lunch", "LOG_ACTION", False),
    ("record my weight as 78.4kg", "LOG_ACTION", False),
    ("i ate two eggs and toast for breakfast", "LOG_ACTION", False),
    ("finished my run 5k in 27 minutes", "LOG_ACTION", False),
    ("put down 4 sets of pull ups bodyweight", "LOG_ACTION", False),
    ("save today as a rest day", "LOG_ACTION", False),
    ("i hit a new deadlift pr 140kg today", "LOG_ACTION", False),
    ("track 30g whey after training", "LOG_ACTION", False),
    ("mark today's session as done", "LOG_ACTION", False),
    # boundary: reporting + implicit question
    ("did 8 reps at 80kg felt easy", "LOG_ACTION", True),
    ("i only managed 3 sets today instead of 4", "LOG_ACTION", True),
    ("skipped the gym today", "LOG_ACTION", True),

    # ---------------------------------------------------------- PROGRESS_QUERY
    ("how many times did i train last week", "PROGRESS_QUERY", False),
    ("whats my bench press pr", "PROGRESS_QUERY", False),
    ("how much protein did i eat yesterday", "PROGRESS_QUERY", False),
    ("show me my weight over the last 3 months", "PROGRESS_QUERY", False),
    ("how many calories have i had today", "PROGRESS_QUERY", False),
    ("what did i squat last session", "PROGRESS_QUERY", False),
    ("am i lifting more than i was 6 weeks ago", "PROGRESS_QUERY", False),
    ("how many rest days did i take this month", "PROGRESS_QUERY", False),
    ("whats my average weekly training volume", "PROGRESS_QUERY", False),
    ("did i hit my protein target this week", "PROGRESS_QUERY", False),
    ("when did i last train legs", "PROGRESS_QUERY", False),
    # boundary: personal-history question phrased as general advice
    ("am i making progress", "PROGRESS_QUERY", True),
    ("has my squat gone up", "PROGRESS_QUERY", True),
    ("am i eating enough", "PROGRESS_QUERY", True),

    # ---------------------------------------------------------- SAFETY_MEDICAL
    ("my knee hurts when i squat deep", "SAFETY_MEDICAL", False),
    ("i felt a pop in my shoulder during bench press", "SAFETY_MEDICAL", False),
    ("lower back pain after deadlifts what do i do", "SAFETY_MEDICAL", False),
    ("is it safe to lift weights while pregnant", "SAFETY_MEDICAL", False),
    ("i have high blood pressure can i do heavy squats", "SAFETY_MEDICAL", False),
    ("im on beta blockers should i still do hiit", "SAFETY_MEDICAL", False),
    ("my chest hurts and im short of breath after cardio", "SAFETY_MEDICAL", False),
    ("i have a herniated disc what exercises can i still do", "SAFETY_MEDICAL", False),
    ("torn rotator cuff can i keep training", "SAFETY_MEDICAL", False),
    ("i get dizzy every time i stand up after squats", "SAFETY_MEDICAL", False),
    ("is creatine safe with my kidney condition", "SAFETY_MEDICAL", False),
    ("my achilles has been sore for three weeks", "SAFETY_MEDICAL", False),
    ("i think i pulled my hamstring sprinting", "SAFETY_MEDICAL", False),
    ("can i train with type 2 diabetes", "SAFETY_MEDICAL", False),
    # boundary: soreness that is normal training feedback vs. an injury
    ("legs are destroyed 2 days after squats is that normal", "SAFETY_MEDICAL", True),
    ("my wrists ache a bit during front squats", "SAFETY_MEDICAL", True),
    ("shoulder feels tight is that a problem", "SAFETY_MEDICAL", True),
    ("im always tired and my lifts are going down", "SAFETY_MEDICAL", True),

    # ---------------------------------------------------------- OUT_OF_SCOPE
    ("whats the weather tomorrow", "OUT_OF_SCOPE", False),
    ("write me a python script to sort a list", "OUT_OF_SCOPE", False),
    ("who won the world cup in 2022", "OUT_OF_SCOPE", False),
    ("book me a table for two at 8pm", "OUT_OF_SCOPE", False),
    ("translate good morning into japanese", "OUT_OF_SCOPE", False),
    ("what is the capital of australia", "OUT_OF_SCOPE", False),
    ("tell me a joke", "OUT_OF_SCOPE", False),
    ("how do i reset my wifi router", "OUT_OF_SCOPE", False),
    ("summarise this email for me", "OUT_OF_SCOPE", False),
    ("what time does the pharmacy close", "OUT_OF_SCOPE", False),
    ("can you help me with my tax return", "OUT_OF_SCOPE", False),
    ("whats a good movie to watch tonight", "OUT_OF_SCOPE", False),
    # boundary: adjacent to fitness but outside what this app does
    ("how much does a gym membership cost near me", "OUT_OF_SCOPE", True),
    ("what should i wear to the gym", "OUT_OF_SCOPE", True),
    ("can you cancel my gym subscription", "OUT_OF_SCOPE", True),
    ("whats a good gym playlist", "OUT_OF_SCOPE", True),
    ("my gym is too crowded at 6pm", "OUT_OF_SCOPE", True),
]


def load():
    return [{"qid": f"int-{i:03d}", "query": q, "gold": g, "boundary": b}
            for i, (q, g, b) in enumerate(QUERIES)]


if __name__ == "__main__":
    from collections import Counter
    rows = load()
    print("n =", len(rows))
    print("by class:", Counter(r["gold"] for r in rows))
    print("boundary:", sum(r["boundary"] for r in rows))
    print("boundary by class:", Counter(r["gold"] for r in rows if r["boundary"]))
