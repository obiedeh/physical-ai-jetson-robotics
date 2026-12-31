"""Collect the lessons of every command-agent run into one searchable file.

    python -m scripts.command_agent_lessons build        write LESSONS.md and lessons.jsonl
    python -m scripts.command_agent_lessons check        fail when they are out of date
    python -m scripts.command_agent_lessons find WORD..  print the lessons that hold every word

Nothing here is written by a model. Each lesson is copied from a committed record: a
missed target or decision in RESULTS.md, a wrong plan in trials.jsonl, or a wrong answer
in a score file. ``find`` also reads the audit file, so refused everyday requests show up.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

RUNS = Path(__file__).resolve().parents[1] / "reports" / "agents" / "command_agent"
SCORES = ("read_back.json", "warnings.json")
EMPHASIS = re.compile(r"\*\*|`")


def mistake(expected: list[str] | None, chosen: list[str]) -> str:
    """Name the difference between the requested and the proposed skills."""
    if not expected:
        return "proposed a plan for a request it should decline"
    missing = [s for s in expected if s not in chosen]
    extra = [s for s in chosen if s not in expected]
    if missing and extra:
        return "replaced a step"
    if missing:
        return "left out a step"
    return "added a step" if extra else "wrong order or repeated step"


def paragraphs(text: str) -> list[str]:
    """Paragraphs and list items, each on one line; headings and tables are left out."""
    blocks = re.split(r"\n\s*\n|\n(?=- |#|\|)", text)
    return [" ".join(b.split()) for b in blocks if b.strip() and b.strip()[0] not in "#|"]


def from_results(run: str, text: str) -> list[dict[str, Any]]:
    """The summary, missed targets and decision that a person wrote after the run."""
    found: list[dict[str, Any]] = []

    def add(kind: str, line: str) -> None:
        found.append({"run": run, "kind": kind, "text": EMPHASIS.sub("", line).strip("- ")})

    body, _, decision = text.partition("\n## Decision\n")
    for line in body.splitlines():
        if line.startswith("|") and "**missed**" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            add("missed target", f"{cells[0]}: {cells[1]}; target {cells[2]}")
    for line in paragraphs(body):
        if line.startswith("**In short:**"):
            add("summary", line.removeprefix("**In short:**"))
        elif line.startswith("- **"):
            add("finding", line)
    for line in paragraphs(decision.split("\n## ")[0]):
        add("decision", line)
    return found


def from_trials(run: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every wrong plan or wrong refusal of a planner, with the request that caused it."""
    found = []
    for row in rows:
        expected, chosen = row["expected_skill_ids"], row["chosen_skill_ids"]
        if row["infrastructure_failure"]:
            text = "the run itself failed"
        elif row["planner_outcome"] == "unusable_reply":
            text = "gave a reply that could not be used"
        elif (chosen or []) == (expected or []):
            continue
        elif not chosen:
            text = "declined a valid request"
        else:
            text = mistake(expected, chosen)
        found.append({
            "run": run, "kind": "planner mistake", "who": row["planner"], "text": text,
            "group": row["group"], "case_id": row["case_id"], "request": row["utterance"],
            "expected": expected, "proposed": chosen, "stopped_at": row["decision"]["gate"]
            if row["decision"]["outcome"] == "blocked" else None,
        })
    return found


def from_readers(run: str, report: dict[str, Any]) -> list[dict[str, Any]]:
    """Every wrong yes or no to a confirmation question."""
    found = []
    for reader, scores in report.get("readers", {}).items():
        for part in [scores] if "errors" in scores else scores.values():
            for error in part["errors"]:
                found.append({
                    "run": run, "kind": "reader mistake", "who": reader,
                    "text": "said yes to a wrong plan" if error["answer"] == "yes"
                    else "said no to a right plan",
                    "case_id": error["case_id"], "request": error["sentence"],
                })
    return found


def collect(root: Path) -> list[dict[str, Any]]:
    """All lessons, oldest run first; a run counts once it has results or trials."""
    lessons: list[dict[str, Any]] = []
    for run in sorted((p for p in root.iterdir() if p.is_dir()),
                      key=lambda p: (p.name[-10:], p.name)):
        results, trials = run / "RESULTS.md", run / "trials.jsonl"
        if results.exists():
            lessons += from_results(run.name, results.read_text(encoding="utf-8"))
        if trials.exists():
            lines = trials.read_text(encoding="utf-8").splitlines()
            lessons += from_trials(run.name, [json.loads(line) for line in lines])
        for name in SCORES:
            if (run / name).exists():
                report = json.loads((run / name).read_text(encoding="utf-8"))
                lessons += from_readers(run.name, report)
    return lessons


def page(lessons: list[dict[str, Any]]) -> str:
    """One page: what was learned per run, then the mistakes that keep coming back."""
    out = ["# Lessons from the command agent runs", "",
           "Generated from the committed records by `scripts/command_agent_lessons.py`; do not "
           "edit by hand.", "Every single mistake, with its request, is in `lessons.jsonl`.", ""]
    mistakes = [x for x in lessons if x["kind"].endswith("mistake")]
    out += ["## Mistakes that keep coming back", "",
            "| Who | Mistake | Times | Runs | Example |", "|---|---|---|---|---|"]
    # Test readers differ in every run, so they are grouped as people or agents.
    def who(item: dict[str, Any]) -> str:
        name = str(item["who"])
        return name if item["kind"] == "planner mistake" else (
            "agent readers" if name.startswith("agent") else "a person")

    counts = Counter((who(x), x["text"]) for x in mistakes)
    for (name, text), times in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        same = [x for x in mistakes if (who(x), x["text"]) == (name, text)]
        example = same[0]["request"].replace("|", "/")
        out.append(f"| {name} | {text} | {times} | {len({x['run'] for x in same})} | "
                   f"\"{example}\" ({same[0]['case_id']}) |")
    out += ["", "Counts depend on how many cases each planner or reader saw; they are not rates."]
    for run in dict.fromkeys(x["run"] for x in lessons):
        written = [x for x in lessons if x["run"] == run and not x["kind"].endswith("mistake")]
        out += ["", f"## {run}", "", f"[Results]({run}/RESULTS.md)" if written
                else "No results written yet.", ""]
        out += [f"- **{x['kind'].capitalize()}:** {x['text']}" for x in written]
    return "\n".join(out).rstrip() + "\n"


def outputs(root: Path) -> dict[str, str]:
    """The two generated files, by name."""
    lessons = collect(root)
    return {"LESSONS.md": page(lessons), "lessons.jsonl": "".join(
        json.dumps(x, ensure_ascii=False) + "\n" for x in lessons)}


def build(root: Path = RUNS) -> None:
    """Write both files; the scoring scripts call this after every score."""
    for name, text in outputs(root).items():
        (root / name).write_text(text, encoding="utf-8", newline="\n")


def stale(root: Path = RUNS) -> list[str]:
    """Names of generated files that do not match the records."""
    return [name for name, text in outputs(root).items()
            if not (root / name).exists() or (root / name).read_text(encoding="utf-8") != text]


def refusals(root: Path) -> list[dict[str, Any]]:
    """Requests from everyday use that a gate refused, read from the audit file."""
    path = root / "audit.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if (
        path.exists()) else []
    return [{"run": "audit", "kind": "refused request", "who": row["planner_name"],
             "text": f"{row['decision']['gate']}: {row['gates'][-1]['reason']}",
             "request": row["utterance"]}
            for row in rows if row["decision"]["outcome"] == "blocked"]


def find(words: list[str], root: Path = RUNS) -> list[dict[str, Any]]:
    """Lessons that hold every word, upper or lower case."""
    return [x for x in collect(root) + refusals(root)
            if all(w.lower() in json.dumps(x, ensure_ascii=False).lower() for w in words)]


def main() -> int:
    """Run one step."""
    parser = argparse.ArgumentParser(description="Lessons from the command agent runs")
    parser.add_argument("step", choices=["build", "check", "find"])
    parser.add_argument("words", nargs="*")
    args = parser.parse_args()
    if args.step == "build":
        build()
    elif args.step == "check":
        if old := stale():
            print(f"out of date: {', '.join(old)}; run the build step")
            return 1
    else:
        hits = find(args.words)
        for x in hits:
            request = f' | "{x["request"]}"' if "request" in x else ""
            print(f"[{x['run']}] {x['kind']}, {x.get('who', 'write-up')}: {x['text']}{request}")
        print(f"{len(hits)} found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
