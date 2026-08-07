"""Stage 1b -- the hand-written, colloquial evaluation set.

These 45 queries were written by the author BEFORE looking at the corpus, in the
register a real gym user types in (lower case, no punctuation discipline, slang,
implicit context).  They are deliberately harder than the synthetic set: nothing
about them was conditioned on any document.

Gold labelling procedure (documented because it is the weak point of any
single-annotator set):
  1. For each query a candidate pool is formed from BM25 top-20 UNION
     MiniLM-zero-shot top-20 UNION BGE-small-zero-shot top-20 (annotate.py).
  2. The annotator reads every pooled candidate and picks the single chunk that
     best answers the query.
  3. If no pooled candidate answers the query, the query is DROPPED and counted
     in `dropped_no_answer_in_corpus` -- it is not silently mapped to a
     near-miss.
  4. Known bias: gold can only be a document that at least one of the three
     first-stage systems surfaced in its top-20, so recall of the pooled
     systems is mildly optimistic.  This is the standard TREC pooling bias and
     it is stated in RESULTS.md.
"""
QUERIES = [
    "legs are destroyed 2 days after squats is that normal or did i hurt something",
    "how much protein do i actually need per day if im 80kg and lifting 4 times a week",
    "does creatine actually do anything or is it a waste of money",
    "can i build muscle and lose fat at the same time",
    "my knee hurts when i squat deep should i stop squatting",
    "how many sets per muscle group per week is enough to grow",
    "should i rest 1 minute or 3 minutes between sets if i want size",
    "is coffee before the gym actually helping or is it placebo",
    "whats a high protein food thats not chicken breast",
    "stretching before lifting good or bad",
    "does foam rolling actually do anything for sore muscles",
    "i only sleep 5 hours a night will that kill my gains",
    "should i do cardio after weights or before",
    "am i overtraining always tired and my lifts are going down",
    "im 45 is it too late to start lifting weights",
    "is it safe to lift weights while pregnant",
    "my kid is 14 can he start weight training or will it stunt his growth",
    "does lifting help with type 2 diabetes and blood sugar",
    "lower back hurts after deadlifts what am i doing wrong",
    "my achilles is sore when i run what should i do about it",
    "kneecap pain going down stairs after leg day",
    "rotator cuff hurts what exercises can i still do",
    "i have high blood pressure is heavy lifting dangerous for me",
    "whats RPE and how do i use it to pick weights",
    "do i need to train to failure on every set",
    "how much weight should i add each week without overdoing it",
    "full range of motion or partial reps for muscle growth",
    "does bench press actually hit the chest more than the shoulders",
    "best ab exercise i can do at home with no equipment",
    "how do i do a romanian deadlift properly",
    "what muscles does a kettlebell swing actually work",
    "how much water should i be drinking when i train",
    "should i take vitamin d in winter as a lifter",
    "is fish oil worth it for sore muscles",
    "is it better to eat all my protein in one meal or spread it out",
    "carb loading before a long run how does that work",
    "how accurate are those body fat scales that use electric current",
    "i lose weight then gain it all back what actually works long term",
    "does running kill my leg gains if i lift the same day",
    "HIIT or steady state cardio for fat loss",
    "how much protein is in an egg",
    "how many calories in 100g of dry oats",
    "is peanut butter good for bulking",
    "how do i do a proper push up for chest",
    "what should i eat to recover after a hard workout",
]
