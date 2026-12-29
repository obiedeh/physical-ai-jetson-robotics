"""Say a plan back to the operator in fixed words, for requests the intent rules cannot read.

The plan is described from the validated skill IDs only. The planner's rationale and the
context never reach the question, so text that misled the planner cannot also describe the
plan. The operator's sentence only selects fixed warnings (``request_cues``), shown first.
Each skill has one phrase that names the object, the destination and the end state, because
those are what a wrong plan gets wrong.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agents.command_agent.request_cues import warnings

Confirm = Callable[[str], bool]
QUESTION_VERSION = "read_back_v2"

PHRASES = {
    "die_into_cup": "pick up the die and drop it into the cup",
    "pick_cup": "pick up the cup and keep holding it above the table",
    "cup_pick_and_place": "pick up the cup and stand it upright on the marked target",
    "roll_and_dump": "shake the cup and tip it out over the tray",
    "cup_return": "put the cup back upright on its original spot",
    "return_to_ready": "move the arm to its ready position without touching anything",
}


def read_back(skill_ids: Sequence[str]) -> str:
    """The question for one plan; different plans always give different questions."""
    if not skill_ids:
        raise ValueError("there is no plan to read back")
    phrases = [PHRASES[skill] for skill in skill_ids]
    if len(phrases) == 1:
        return f"Right now I will {phrases[0]}, and nothing else. Go ahead?"
    steps = " ".join(f"{index}) {phrase}." for index, phrase in enumerate(phrases, 1))
    return f"Right now I will do {len(phrases)} things, in this order: {steps} Go ahead?"


def question(utterance: str, skill_ids: Sequence[str]) -> str:
    """The question with a warning for each difference found; no warning is no assurance."""
    plan = read_back(skill_ids)
    found = warnings(utterance, skill_ids, PHRASES)
    if not found:
        return plan
    return "\n".join(["CHECK THIS FIRST:", *(f"- {text}" for text in found), plan])
