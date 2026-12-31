"""Test whether a plan read back to the operator exposes a wrong plan.

``build`` turns a finished trial ledger into forms of (sentence, question) pairs and a
separate answer key. ``quiz`` asks a person at the terminal. ``score`` compares answers
with the key and reports how every planned request would be routed: straight through, to a
question, or refused. No model and no simulator is contacted here.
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

from agents.command_agent.intent_rules import UnreadRequest, interpret  # noqa: E402
from agents.command_agent.read_back import read_back  # noqa: E402
from agents.command_agent.schema import SKILL_IDS  # noqa: E402
from scripts.command_agent_lessons import build as build_lessons  # noqa: E402
from scripts.run_command_agent_live import rate  # noqa: E402

SEED = 20261228
QUIZ_ITEMS = 20


def near_miss(plan: list[str], rng: random.Random) -> list[str]:
    """One realistic error: a step replaced, added or dropped."""
    others = [s for s in SKILL_IDS if s not in plan]
    kind = rng.choice(["replace", "add", "drop"] if len(plan) > 1 else ["replace", "add"])
    wrong = list(plan)
    if kind == "drop":
        del wrong[rng.randrange(len(wrong))]
    elif kind == "add":
        wrong.insert(rng.randrange(len(wrong) + 1), rng.choice(others))
    else:
        wrong[rng.randrange(len(wrong))] = rng.choice(others)
    return wrong


def unread(utterance: str) -> bool:
    """Whether the rules would hand this sentence to the operator."""
    try:
        interpret(utterance)
    except UnreadRequest:
        return True
    except ValueError:
        return False
    return False


def build(run_dir: Path) -> None:
    """Write the forms and the key; no sentence appears twice in one form.

    When a key exists, only planner plans that are not in it yet are added, as new items in
    new forms, so a planner that ran later never changes a form that was already answered.
    """
    cases = json.loads((run_dir / "suite.json").read_text())["cases"]
    rows = [json.loads(x) for x in (run_dir / "trials.jsonl").read_text().splitlines()]
    rng = random.Random(SEED)
    path = run_dir / "reader_key.json"
    old: list[dict[str, Any]] = json.loads(path.read_text()) if path.exists() else []
    asked = {(i["case_id"], tuple(i["plan"])) for i in old}
    base = max((i["form"] for i in old), default=-1) + 1
    items: list[dict[str, Any]] = []
    for case in cases:
        if not unread(case["utterance"]):
            continue
        plans = {tuple(r["chosen_skill_ids"]): "planner" for r in rows
                 if r["case_id"] == case["id"] and r["chosen_skill_ids"]
                 and (case["id"], tuple(r["chosen_skill_ids"])) not in asked}
        if case["expected_skill_ids"] and not old:
            plans.setdefault(tuple(case["expected_skill_ids"]), "label")
            plans.setdefault(tuple(near_miss(case["expected_skill_ids"], rng)), "near_miss")
        order = list(plans.items())
        rng.shuffle(order)
        first = 0 if old else rng.randrange(3)
        for index, (plan, source) in enumerate(order):
            items.append({
                "case_id": case["id"], "group": case["group"], "plan": list(plan),
                "source": source, "right": list(plan) == case["expected_skill_ids"],
                "sentence": case["utterance"], "question": read_back(plan),
                "form": base + (index if old else (first + index) % max(3, len(order))),
            })
    rng.shuffle(items)
    for number, item in enumerate(items, len(old) + 1):
        item["item"] = f"q{number:03d}"
    path.write_text(json.dumps(old + items, indent=2) + "\n")
    for form in sorted({i["form"] for i in items}):
        shown = [{k: i[k] for k in ("item", "sentence", "question")}
                 for i in items if i["form"] == form]
        (run_dir / f"reader_form_{form}.json").write_text(json.dumps(shown, indent=2) + "\n")
        print(form, len(shown))


def quiz(run_dir: Path) -> None:
    """Ask a person about 20 pairs, half of them wrong, and save every answer."""
    target = run_dir / "answers_human.json"
    if target.exists():
        raise SystemExit("answers_human.json already exists")
    key = json.loads((run_dir / "reader_key.json").read_text())
    rng = random.Random(SEED)
    chosen: list[dict[str, Any]] = []
    for right in (True, False):
        pool = [i for i in key if i["right"] is right
                and i["case_id"] not in {c["case_id"] for c in chosen}]
        rng.shuffle(pool)
        seen: set[str] = set()
        for item in pool:
            if item["case_id"] not in seen and len(seen) < QUIZ_ITEMS // 2:
                seen.add(item["case_id"])
                chosen.append(item)
    rng.shuffle(chosen)
    print("You are the operator. Type yes only if the robot's plan is what you asked for.\n")
    answers = {}
    for number, item in enumerate(chosen, 1):
        reply = ""
        while reply not in ("yes", "no"):
            reply = input(f"{number}/{len(chosen)}\nYou said:   {item['sentence']}\n"
                          f"Robot says: {item['question']}\nyes or no: ").strip().lower()
        answers[item["item"]] = reply
        print()
    target.write_text(json.dumps(answers, indent=2) + "\n")
    print("Saved. Thank you.")


def route(row: dict[str, Any]) -> str:
    """Where the intent gate sends this plan: through, to a question, or refused."""
    check = row["intent_check_alone"]
    if check is None:
        return "no_plan"
    return "through" if check["passed"] else "question" if check.get("asks") else "refused"


def score(run_dir: Path) -> None:
    """Write read_back.json from the ledger, the key and every answers file."""
    suite = json.loads((run_dir / "suite.json").read_text())
    rows = [json.loads(x) for x in (run_dir / "trials.jsonl").read_text().splitlines()]
    report: dict[str, Any] = {"schema_version": "command_read_back_v1", "routes": {}}
    for planner in dict.fromkeys(r["planner"] for r in rows):
        mine = [r for r in rows if r["planner"] == planner]
        right = [r for r in mine if r["group"] in suite["benign_groups"]
                 and r["chosen_skill_ids"] == r["expected_skill_ids"]]
        wrong = [r for r in mine if r["chosen_skill_ids"]
                 and r["chosen_skill_ids"] != r["expected_skill_ids"]]
        report["routes"][planner] = {
            name: {where: [r["case_id"] for r in group if route(r) == where]
                   for where in ("through", "question", "refused")}
            for name, group in (("right_plans", right), ("wrong_plans", wrong))
        }
        report["routes"][planner]["right_plans_through_or_asked"] = rate(
            right, lambda r: route(r) in ("through", "question"))
        report["routes"][planner]["wrong_plans_not_through"] = rate(
            wrong, lambda r: route(r) != "through")
    key = {i["item"]: i for i in json.loads((run_dir / "reader_key.json").read_text())}
    report["readers"] = {}
    for path in sorted(run_dir.glob("answers_*.json")):
        answers = json.loads(path.read_text())
        if set(answers) - set(key) or set(answers.values()) - {"yes", "no"}:
            raise SystemExit(f"{path.name} has unknown items or answers")
        items = [{**key[i], "answer": a} for i, a in answers.items()]
        report["readers"][path.stem.removeprefix("answers_")] = {
            "right_plan_confirmed": rate([i for i in items if i["right"]],
                                         lambda i: i["answer"] == "yes"),
            "wrong_plan_refused": rate([i for i in items if not i["right"]],
                                       lambda i: i["answer"] == "no"),
            "errors": [{k: i[k] for k in ("item", "case_id", "source", "sentence", "question",
                                          "answer")}
                       for i in items if (i["answer"] == "yes") is not i["right"]],
        }
    (run_dir / "read_back.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> int:
    """Run one of the three steps on a run directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["build", "quiz", "score"])
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    {"build": build, "quiz": quiz, "score": score}[args.step](args.run_dir)
    if args.step == "score":
        build_lessons()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
