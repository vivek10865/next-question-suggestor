"""Offline self-check (no API keys needed). Run: .venv\\Scripts\\python backend\\tests\\test_pipeline.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from chunker import compact_locations
from generator import is_quoted, named_sources, normalize_domains, validate_suggestions

# A question naming a race searches only that race's guide plus the shared rules.
FILES = {"ironman_70_3_goa_2026_athlete_guide.pdf", "ironman_70_3_durban_2026_athlete_guide.pdf",
         "ironman_70_3_western_australia_2026_athlete_guide.pdf", "ironman_western_australia_2026_athlete_guide.pdf",
         "ironman_2026_competition_rules.pdf", "ironman_70_3_training_plan.pdf"}
assert named_sources("What is the swim cutoff at IRONMAN 70.3 Goa?", FILES) == {
    "ironman_70_3_goa_2026_athlete_guide.pdf", "ironman_2026_competition_rules.pdf"}
assert named_sources("Penalty for drafting?", FILES) is None                       # no race named
assert named_sources("Run cutoff at IRONMAN 70.3 Western Australia?", FILES) == {
    "ironman_70_3_western_australia_2026_athlete_guide.pdf", "ironman_2026_competition_rules.pdf"}
assert named_sources("Swim start time at IRONMAN Western Australia?", FILES) == {
    "ironman_western_australia_2026_athlete_guide.pdf", "ironman_2026_competition_rules.pdf"}
assert len(named_sources("Compare Goa and Durban bike courses", FILES)) == 3

# Evidence check tolerates PDF artifacts but not paraphrase.
pdf = "water tem- perature is greater than 83.8 degrees. Zone 1 – Under 33 minutes - Orange Zone 2"
assert is_quoted("water temperature is greater than 83.8 degrees", pdf)
assert is_quoted("Zone 1 - Under 33 minutes - Orange; Zone 2", pdf)
assert is_quoted("water temperature is ... Under 33 minutes", pdf)
assert not is_quoted("water is warmer than 83.8 degrees", pdf)
assert not is_quoted("water ... 83.8", pdf)  # too little real text left after short parts are skipped

# Consecutive lines collapse into ranges; pages are kept as-is.
assert compact_locations([{"page": 2}, {"line": 1}, {"line": 2}, {"line": 4}]) == [
    {"page": 2}, {"line_start": 1, "line_end": 2}, {"line_start": 4, "line_end": 4}]

assert normalize_domains(["swim", "General", "nonsense"]) == ["Swim"]
assert normalize_domains("nonsense") == ["General"]

# evidence_map holds the chunks follow-ups may quote.
evidence_map = {"c1": "The long run builds to 90 minutes in week 10 at an easy pace."}


def suggestion(**overrides):
    item = {"question": "How long is the week 10 long run?", "evidence": "builds to 90 minutes in week 10",
            "source_id": "c1", "relevance": 5, "domains": ["Run"]}
    return {**item, **overrides}


def kept(*items, answer_domains=("Run",)):
    return validate_suggestions(list(items), evidence_map, list(answer_domains))


assert len(kept(suggestion())) == 1
assert kept(suggestion(evidence="builds up to ninety minutes")) == []    # paraphrased evidence
assert kept(suggestion(source_id="c9")) == []                            # chunk not allowed
assert kept(suggestion(relevance=3)) == []                               # model rated it weak
assert len(kept(suggestion(domains=["Transition"]))) == 1              # topic tag only affects ranking
assert len(kept(suggestion(), suggestion())) == 1                        # duplicate question
assert len(kept(*(suggestion(question=f"Q{n}?") for n in range(5)))) == 3  # at most 3

# With question/answer text: drop repeats and unrelated questions, rank by shared key words.
QUESTION, ANSWER = "How long is the long run?", "It builds to 90 minutes in week 10."
evidence_map["c1"] += " Run it at an easy conversational pace. Strides follow on Sundays."
ranked = validate_suggestions([
    suggestion(question="When are strides done?", evidence="Strides follow on Sundays"),            # no shared word
    suggestion(question="What pace is the long run?", evidence="easy conversational pace"),         # long, run
    suggestion(question="How long is the week 10 long run?", evidence="builds to 90 minutes in week 10"),  # repeats answer
    suggestion(question="What pace should the run be?", evidence="Run it at an easy conversational pace"),  # run
], evidence_map, ["Run"], QUESTION, ANSWER)
assert [s["question"] for s in ranked] == ["What pace is the long run?", "What pace should the run be?"], ranked

# A fact the answer already gave, reworded, is dropped by its numbers; a new fact is kept.
evidence_map["c1"] += " Aid stations are at 5.9 km and 8.4 km."
reworded = validate_suggestions(
    [suggestion(question="Which km marks have aid stations on the long run?", evidence="Aid stations are at 5.9 km and 8.4 km")],
    evidence_map, ["Run"], QUESTION, "Aid at 8.4 km and 5.9 km along the run.")
assert reworded == [], reworded

# Closeness to the user's question outranks matching the answer's topic tag only.
close_q = suggestion(question="What pace is the long run?", evidence="easy conversational pace", domains=["Transition"])
tagged = suggestion(question="When are strides done on the run?", evidence="Strides follow on Sundays", domains=["Run"])
order = validate_suggestions([tagged, close_q], evidence_map, ["Run"], QUESTION, ANSWER)
assert order[0]["question"] == "What pace is the long run?", order

print("All checks passed")
