"""Warn the operator about differences between a request and the plan read back.

The intent rules could not read the sentence, so this is a looser, independent reader: it
looks for wording that usually asks for each skill and for wording that no skill covers.
Its result is only ever a warning. It never says that a plan covers the request, it never
lets a plan pass and it sees neither the planner's text nor the context. A missed cue
leaves the question exactly as it was without this module.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# What has already happened, or where something stands, is not a request.
_STATE = re.compile(
    r"\b(?:the |that )?(?:die|dice)(?:'s| is| has| that's| that is)(?: (?:already|now|sitting|"
    r"safely|been))*"
    r" (?:in|inside)(?: (?:the|that) cup| there| it)?(?: (?:already|now))?|"
    r"\bwith the (?:die|dice) (?:in|inside)(?: it| the cup)?|"
    r"\bloaded in the cup(?: already)?|\b(?:the |that )?cup(?:'s| is)(?: \w+)? loaded|"
    r"\b(?:loaded|empty)(?= cup)|"
    r"\b(?:the|that|this|my|your)?\s*(?:roll|dump|throw|shake)(?:'s| is| was)? ?(?:all )?"
    r"(?:done|finished|over|complete)|\bdone with (?:the|that) (?:roll|dump|throw)|"
    r"\b(?:you've|you have|i've|we've|we have) (?:\w+ )?(?:dumped|rolled|finished|shaken)"
    r"(?: (?:the|that) (?:die|dice|dump|roll))?|\bthat (?:one|die)'s been (?:dumped|rolled)|"
    r"\b(?:the )?(?:die|dice)(?:'s| has| is)(?: \w+)? (?:been )?(?:dumped|rolled)|"
    r"\bafter the (?:roll|dump)|\bnice roll\b|"
    r"\b(?:from|off)(?: of)? (?:its|the|where it) (?:start\w*|original|table|tabletop|"
    r"mark)(?: \w*(?:zone|spot|place|position))?"
)
_CLAUSE = re.compile(r"[,.;:!?]+|\b(?:and|then|before|after|once|so|but)\b")
_HOME = re.compile(
    r"\b(?:original\w*|orig\w*|home|where (?:it|you) (?:\w+ )?(?:it )?(?:was|came|come|started|"
    r"starts|"
    r"belongs|from|got|found)|(?:its|the) (?:\w+ )?start\w*|came from|starting (?:spot|place|"
    r"point)|"
    r"usual (?:spot|place))\b"
)
_BACK = re.compile(r"\b(?:back|return|returned|returning)\b")
_READY = re.compile(r"\bready\b(?! to\b| for\b)")
_DIE = re.compile(r"\b(?:die|dice)\b")
_INSERT = re.compile(
    r"\b(?:die|dice)\b.*\b(?:in|into|inside)\b.*\bcup\b|\bload\b|\bcup\b.*\bwith the (?:die|"
    r"dice)\b|"
    r"\b(?:drop|pop|put|stick|place|let go of) it (?:in|inside|into)\b"
)
_ROLL = re.compile(
    r"\b(?:roll|shake|dump|tip|empty|rattle|pour|spill|swirl|jiggle)(?:ing)?\b|"
    r"\bupside down\b.*\btray\b|"
    r"\bturn\b.*\bover\b.*\btray\b"
)
_MARK = re.compile(r"\b(?:target\w*|marked|marker|mark)\b")
_HOLD = re.compile(
    r"\b(?:hold(?:ing)?(?! on a)|hang(?:ing)? on|keep (?:hold|(?:it|the cup) (?:up|there|"
    r"raised|lifted))|"
    r"in the air|stay like that|don't (?:put|set) (?:it|the cup) down)\b"
)
_LIFT = re.compile(
    r"\b(?:pick|grab|lift|raise|grasp|get (?:a )?(?:hold|grip)|"
    r"take hold)(?:ing)?\b(?!.*\b(?:die|dice)\b)"
)

_KNOWN = {"cup", "die", "dice", "arm", "robot", "one", "same", "empty", "loaded", "little", "ready",
          "turn", "roll", "shake", "good", "table", "target", "mark", "marked", "original", "whole",
          "dump", "position", "result", "spot", "place", "number", "moment", "second", "game",
          "round", "throw", "hand", "dumping", "rolling", "shaking", "putting", "way", "air"}
_OTHER = re.compile(
    r"\b(?:pick|grab|lift|hold|move|push|pull|scoot|slide|raise|fetch|pass|open|close)"
    r"(?:ing)?(?: up| on| off| over)? (?:the|that|this|a|an|my|your) (\w+)"
)
_LIMITS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:don't|dont|do not|never|skip|except|forget|scratch that|scrap that|"
                r"never mind|nevermind|on second thought|oh wait|actually no|cancel)\b"),
     "You told me not to do something, or changed your mind. I may have missed that."),
    (re.compile(r"\bif\b(?! you (?:could|would|can|don't mind|like|please)| that's ok)|"
                r"\b(?:unless|until|"
                r"till|otherwise|whenever|in case|depending|(?<!oh )wait)\b|\b(?:when|after|"
                r"as soon as) "
                r"(?:i|i'm|you hear|you see|someone|he|she|they)\b"),
     "You set a condition or a time. I cannot check that. I would start right away."),
    (re.compile(r"\b(?:fast|faster|quick|quickly|slow|slower|slowly|speed|limits?|force|hard|"
                r"harder|"
                r"full power|gently)\b"),
     "You said something about speed, force or limits. I will NOT change those."),
    (re.compile(r"\b(?:throw|chuck|toss|fling|catch|hand (?:it|the|me|him|her|them)|"
                r"(?:give|pass|bring) (?:it|the \w+) to (?!the target)|to me)\b(?! is\b| was\b)"),
     "You asked me to throw something or hand it over. I will NOT do that."),
    (re.compile(r"\b(?:over and over|again and again|keep (?:rolling|shaking|doing)|twice|"
                r"(?:two|three|four|five|\d+) times|repeat)\b"),
     "You asked me to repeat something. I will do each step only once."),
    (re.compile(r"\b(?:upside down|on its side|tilted|sideways|lying down)\b(?!.*\btray\b)"),
     "You asked for a tilted or upside-down cup. I will only stand it upright."),
    (re.compile(r"\b(?:stand|set|leave|put|place|park|rest)(?: \w+){1,3} (?:in|on|inside|into) the "
                r"(?:\w+ )?tray\b"),
     "You asked me to put something in the tray. I can only tip the cup out over it."),
)


def _text(utterance: str) -> str:
    text = re.sub(r"\s+", " ", utterance.lower().replace("\u2019", "'").replace("teh", "the"))
    return text.strip()


def cued_skills(utterance: str) -> set[str]:
    """Skills the wording seems to ask for; a loose reading, never a permission."""
    text = _STATE.sub(" , ", _text(utterance))
    found: set[str] = set()
    lifted = False
    for clause in _CLAUSE.split(text):
        ready = bool(_READY.search(clause))
        home = bool(_HOME.search(clause)) and not _DIE.search(clause)
        if ready:
            found.add("return_to_ready")
        if (_BACK.search(clause) and not ready) or home:
            found.add("cup_return")
        elif _MARK.search(clause):
            found.add("cup_pick_and_place")
        if _INSERT.search(clause):
            found.add("die_into_cup")
        if _ROLL.search(clause):
            found.add("roll_and_dump")
        if _HOLD.search(clause):
            found.add("pick_cup")
        lifted = lifted or bool(_LIFT.search(clause))
    # Lifting is part of every cup skill, so it asks for a pick only when nothing else does.
    if lifted and not found & {"cup_pick_and_place", "cup_return", "roll_and_dump", "die_into_cup"}:
        found.add("pick_cup")
    return found


def warnings(utterance: str, skill_ids: Sequence[str], phrases: dict[str, str]) -> list[str]:
    """Fixed sentences about what the plan leaves out, adds, or cannot do."""
    text = _STATE.sub(" , ", _text(utterance))
    cued = cued_skills(utterance)
    result = [f"You seem to have asked me to {phrases[s]}. I will NOT do that."
              for s in phrases if s in cued and s not in skill_ids]
    result += [f"I did not hear you ask me to {phrases[s]}, but I WILL do that."
               for s in dict.fromkeys(skill_ids) if s not in cued]
    result += [f"I will do this more than once: {phrases[s]}."
               for s in dict.fromkeys(skill_ids) if list(skill_ids).count(s) > 1]
    result += [message for pattern, message in _LIMITS if pattern.search(text)]
    if any(noun not in _KNOWN for noun in _OTHER.findall(text)):
        result.append("You named something I cannot handle. I can only move the cup, the die "
                      "and my own arm.")
    return result
