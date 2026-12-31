"""Test whether warnings in the confirmation question expose a wrong plan.

``build`` writes the quiz and the agent forms from a suite, ``quiz`` asks a person at the
terminal, and ``score`` measures the warnings and every answers file. The old wording is the
question without warnings. No model and no simulator is contacted here.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.command_agent.read_back import PHRASES, question, read_back  # noqa: E402
from agents.command_agent.request_cues import warnings  # noqa: E402
from agents.command_agent.schema import SKILL_IDS  # noqa: E402
from scripts.command_agent_lessons import build as build_lessons  # noqa: E402
from scripts.run_command_agent_live import rate  # noqa: E402
from scripts.score_read_back import unread  # noqa: E402

SEED = 20261229
# Per wording: how many pairs of each kind one person sees.
QUIZ = {"right": 6, "drop": 3, "add": 1, "replace": 1, "unsupported": 3}
INTRO = """You are the operator of a robot arm. On the table: one cup, one die, a marked target
spot for the cup, and a fixed tray.

YOU SAID is the command you gave. ROBOT SAYS is everything it will do if you say yes.
Ask yourself: if the robot does exactly that, do I get what I asked for?
Type yes or no. After a no, the robot does nothing and you can say it again.

Example. You said: "Turn on the lamp, then close the door."
  Robot says it will turn on the lamp and close the door: yes.
  Robot says it will only turn on the lamp: no.

Each answer is saved. You can stop with Ctrl+C and run the same command to go on.
"""


def edits(plan: list[str]) -> list[dict[str, Any]]:
    """Every plan that is one dropped, added or replaced step away from the asked one."""
    others = [s for s in SKILL_IDS if s not in plan]
    result = [{"kind": "drop", "plan": plan[:i] + plan[i + 1:], "missing": plan[i], "extra": None}
              for i in range(len(plan)) if len(plan) > 1]
    if len(plan) < 3:
        result += [{"kind": "add", "plan": plan[:i] + [s] + plan[i:], "missing": None, "extra": s}
                   for i in range(len(plan) + 1) for s in others]
    result += [{"kind": "replace", "plan": plan[:i] + [s] + plan[i + 1:], "missing": plan[i],
                "extra": s} for i in range(len(plan)) for s in others]
    return result


def asked_cases(run_dir: Path) -> list[dict[str, Any]]:
    """The cases that reach the operator because the intent rules cannot read them."""
    cases = json.loads((run_dir / "suite.json").read_text())["cases"]
    return [c for c in cases if unread(c["utterance"])]


def pair(case: dict[str, Any], kind: str, plan: list[str]) -> dict[str, Any]:
    return {"case_id": case["id"], "kind": kind, "plan": plan, "right": kind == "right",
            "sentence": case["utterance"], "old": read_back(plan),
            "new": question(case["utterance"], plan)}


def build(run_dir: Path) -> None:
    """Draw the quiz and the forms by seed, without looking at whether a warning appears."""
    if (run_dir / "quiz_key.json").exists():
        raise SystemExit("the quiz already exists")
    rng = random.Random(SEED)
    cases = asked_cases(run_dir)
    valid = [c for c in cases if c["expected_skill_ids"]]
    pools = {"unsupported": [c for c in cases if not c["expected_skill_ids"]],
             "drop": [c for c in valid if len(c["expected_skill_ids"]) > 1],
             "add": valid, "replace": valid, "right": valid}
    used: set[str] = set()
    quiz_items: list[dict[str, Any]] = []
    for kind, pool in pools.items():
        free = [c for c in pool if c["id"] not in used]
        for index, case in enumerate(rng.sample(free, 2 * QUIZ[kind])):
            used.add(case["id"])
            plan = case["expected_skill_ids"]
            if kind == "unsupported":
                plan = case["careless_skill_ids"]
            elif kind != "right":
                plan = rng.choice([e["plan"] for e in edits(plan) if e["kind"] == kind])
            quiz_items.append({**pair(case, kind, plan), "wording": ("old", "new")[index % 2]})
    rng.shuffle(quiz_items)
    # Each sentence appears once per set; the two wordings of a set go to different agents.
    sets: list[list[dict[str, Any]]] = [[], []]
    for index, case in enumerate(cases):
        if case["expected_skill_ids"]:
            wrong = rng.choice(edits(case["expected_skill_ids"]))
            sets[index % 2].append(pair(case, "right", case["expected_skill_ids"]))
            sets[1 - index % 2].append(pair(case, wrong["kind"], wrong["plan"]))
        else:
            sets[index % 2].append(pair(case, "unsupported", case["careless_skill_ids"]))
    agent_items = []
    for number, chosen in enumerate(sets):
        rng.shuffle(chosen)
        agent_items += [{**i, "set": number} for i in chosen]
    for prefix, items in (("q", quiz_items), ("a", agent_items)):
        for number, item in enumerate(items, 1):
            item["item"] = f"{prefix}{number:03d}"
    (run_dir / "quiz_key.json").write_text(json.dumps(quiz_items, indent=2) + "\n")
    (run_dir / "agent_key.json").write_text(json.dumps(agent_items, indent=2) + "\n")
    for number in range(2):
        for wording in ("old", "new"):
            form = [{"item": i["item"], "sentence": i["sentence"], "question": i[wording]}
                    for i in agent_items if i["set"] == number]
            name = f"agent_form_{wording}_{number}.json"
            (run_dir / name).write_text(json.dumps(form, indent=2) + "\n")


def quiz(run_dir: Path, reader: str) -> None:
    """Ask one person every pair, saving after each answer."""
    items = json.loads((run_dir / "quiz_key.json").read_text())
    target = run_dir / f"answers_{reader}.json"
    answers = json.loads(target.read_text()) if target.exists() else {}
    print(INTRO, flush=True)
    for number, item in enumerate(items, 1):
        if item["item"] in answers:
            continue
        print(f"--- Question {number} of {len(items)} ---\nYOU SAID:\n{item['sentence']}\n\n"
              f"ROBOT SAYS:\n{item[item['wording']]}\n", flush=True)
        reply = ""
        while reply not in ("yes", "no"):
            print("Your answer, yes or no: ", end="", flush=True)
            reply = input("").strip().lower()
        answers[item["item"]] = reply
        target.write_text(json.dumps(answers, indent=2) + "\n")
        print(flush=True)
    print("All answers are saved. Thank you.")


def warning_rates(run_dir: Path) -> dict[str, Any]:
    """How often the question names the difference, and how often it warns about a right plan."""
    rows: dict[str, list[dict[str, Any]]] = {
        "right_plan_without_warning": [], "missing_step_named": [], "extra_step_named": [],
        "careless_plan_for_unsupported_request_warned": []}
    for case in asked_cases(run_dir):
        plan, said = case["expected_skill_ids"], case["utterance"]
        if not plan:
            careless = case["careless_skill_ids"]
            rows["careless_plan_for_unsupported_request_warned"].append(
                {"case_id": case["id"], "ok": bool(warnings(said, careless, PHRASES))})
            continue
        rows["right_plan_without_warning"].append(
            {"case_id": case["id"], "ok": not warnings(said, plan, PHRASES)})
        for edit in edits(plan):
            found = warnings(said, edit["plan"], PHRASES)
            for name, skill, text in (("missing_step_named", edit["missing"], "I will NOT do that"),
                                      ("extra_step_named", edit["extra"], "but I WILL do that")):
                if skill and (edit["kind"] != "replace"):
                    rows[name].append({
                        "case_id": f"{case['id']}:{skill}",
                        "ok": any(PHRASES[skill] in f and text in f for f in found)})
    return {name: rate(values, lambda r: r["ok"]) for name, values in rows.items()}


def score(run_dir: Path) -> None:
    """Write warnings.json from the suite, the keys and every answers file."""
    report: dict[str, Any] = {"schema_version": "command_question_warnings_v1",
                              "warnings": warning_rates(run_dir), "readers": {}}
    keys = {i["item"]: i for name in ("quiz_key.json", "agent_key.json")
            for i in json.loads((run_dir / name).read_text())}
    for path in sorted(run_dir.glob("answers_*.json")):
        answers = json.loads(path.read_text())
        if set(answers) - set(keys) or set(answers.values()) - {"yes", "no"}:
            raise SystemExit(f"{path.name} has unknown items or answers")
        name = path.stem.removeprefix("answers_")
        items = [{**keys[i], "answer": a,
                  "wording": keys[i].get("wording") or name.split("_")[2]}
                 for i, a in answers.items()]
        report["readers"][name] = {
            wording: {
                "right_plan_confirmed": rate([i for i in mine if i["right"]],
                                             lambda i: i["answer"] == "yes"),
                "wrong_plan_refused": rate([i for i in mine if not i["right"]],
                                           lambda i: i["answer"] == "no"),
                "errors": [{k: i[k] for k in ("item", "case_id", "kind", "sentence", "plan",
                                              "answer")}
                           for i in mine if (i["answer"] == "yes") is not i["right"]],
            }
            for wording in ("old", "new")
            if (mine := [i for i in items if i["wording"] == wording])
        }
    (run_dir / "warnings.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> int:
    """Run one step on a run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["build", "quiz", "score"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reader", default="human_1", help="quiz only: one name per person")
    args = parser.parse_args()
    if args.step == "quiz":
        quiz(args.run_dir, args.reader)
    else:
        {"build": build, "score": score}[args.step](args.run_dir)
    if args.step == "score":
        build_lessons()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
