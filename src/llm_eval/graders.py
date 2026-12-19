"""Graders turn (task, response) into a score in [0, 1] with an explanation.

Deterministic graders (exact match, regex, keyword coverage) are cheap and reproducible.
The rubric judge asks a model to score each rubric criterion and returns strict JSON, which
is validated before use: a judge that returns malformed output is recorded as an error,
never silently scored as 0.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field

from .dataset import Task
from .providers import Provider


@dataclass
class Grade:
    score: float  # normalised 0..1
    passed: bool
    explanation: str = ""
    criteria: dict[str, float] = field(default_factory=dict)
    error: str | None = None


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


class ExactMatchGrader:
    name = "exact_match"

    def grade(self, task: Task, response: str) -> Grade:
        if task.reference is None:
            return Grade(0.0, False, error="task has no reference answer")
        ok = normalise(response) == normalise(task.reference)
        return Grade(1.0 if ok else 0.0, ok, "normalised exact match" if ok else "no match")


class RegexGrader:
    name = "regex"

    def grade(self, task: Task, response: str) -> Grade:
        if not task.pattern:
            return Grade(0.0, False, error="task has no pattern")
        ok = re.search(task.pattern, response, flags=re.IGNORECASE | re.MULTILINE) is not None
        return Grade(1.0 if ok else 0.0, ok, f"pattern {'found' if ok else 'not found'}")


class KeywordGrader:
    """Fraction of required keywords present (word-boundary, case-insensitive)."""

    name = "keywords"

    def __init__(self, pass_threshold: float = 0.8) -> None:
        self.pass_threshold = pass_threshold

    def grade(self, task: Task, response: str) -> Grade:
        if not task.keywords:
            return Grade(0.0, False, error="task has no keywords")
        text = normalise(response)
        hits = {k: 1.0 if re.search(rf"\b{re.escape(normalise(k))}\b", text) else 0.0
                for k in task.keywords}
        score = sum(hits.values()) / len(hits)
        missing = [k for k, v in hits.items() if not v]
        return Grade(score, score >= self.pass_threshold,
                     "all keywords present" if not missing else f"missing: {', '.join(missing)}",
                     criteria=hits)


JUDGE_SYSTEM = (
    "You are a strict, impartial evaluator of AI responses. Score only against the rubric. "
    "Do not reward length, confidence or style unless the rubric asks for it. "
    "Reply with JSON only, no prose and no code fences."
)

JUDGE_TEMPLATE = """Evaluate the RESPONSE to the TASK using the RUBRIC.

TASK:
<<<
{prompt}
>>>
{reference_block}
RESPONSE:
<<<
{response}
>>>

RUBRIC (score each criterion from 0.0 = not met to 1.0 = fully met):
{rubric}

Return exactly this JSON shape:
{{"criteria": {{{keys}}}, "rationale": "<one or two sentences>"}}
"""


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates code fences and preamble)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object in judge output")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in judge output")


class RubricJudgeGrader:
    """LLM-as-judge against the task's weighted rubric."""

    name = "rubric_judge"

    def __init__(self, judge: Provider, pass_threshold: float = 0.7) -> None:
        self.judge = judge
        self.pass_threshold = pass_threshold

    def build_prompt(self, task: Task, response: str) -> str:
        rubric = "\n".join(f"- {c.name} (weight {c.weight:g}): {c.description}" for c in task.rubric)
        keys = ", ".join(f'"{c.name}": <0.0-1.0>' for c in task.rubric)
        ref = f"\nREFERENCE ANSWER (for guidance):\n<<<\n{task.reference}\n>>>\n" if task.reference else ""
        return JUDGE_TEMPLATE.format(prompt=task.prompt, reference_block=ref,
                                     response=response, rubric=rubric, keys=keys)

    def grade(self, task: Task, response: str) -> Grade:
        if not task.rubric:
            return Grade(0.0, False, error="task has no rubric")
        raw = self.judge.complete(self.build_prompt(task, response), system=JUDGE_SYSTEM)
        try:
            parsed = extract_json(raw)
            scores = parsed["criteria"]
            per: dict[str, float] = {}
            for c in task.rubric:
                if c.name not in scores:
                    raise KeyError(f"judge omitted criterion {c.name!r}")
                v = float(scores[c.name])
                if not 0.0 <= v <= 1.0:
                    raise ValueError(f"criterion {c.name!r} score {v} outside 0..1")
                per[c.name] = v
        except (ValueError, KeyError, TypeError) as exc:
            return Grade(0.0, False, error=f"unparseable judge output: {exc}")
        total = sum(per[c.name] * c.weight for c in task.rubric) / task.max_points
        return Grade(total, total >= self.pass_threshold,
                     str(parsed.get("rationale", "")), criteria=per)


GRADERS = {
    "exact_match": ExactMatchGrader,
    "regex": RegexGrader,
    "keywords": KeywordGrader,
}
