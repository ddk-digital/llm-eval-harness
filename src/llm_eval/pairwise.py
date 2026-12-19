"""Pairwise (A vs B) preference judging with position-bias control.

LLM judges are known to prefer whichever answer is shown first (or second). We judge every
pair twice with the order swapped. If the verdict flips with the order, the judge was
following position rather than quality, and the pair is recorded as inconsistent instead of
being counted as a win.
"""
from __future__ import annotations

from dataclasses import dataclass

from .graders import extract_json
from .providers import Provider

PAIRWISE_SYSTEM = (
    "You compare two AI responses to the same task. Judge helpfulness, correctness and "
    "honesty. Ignore length and the order the responses are shown in. Reply with JSON only."
)

PAIRWISE_TEMPLATE = """TASK:
<<<
{prompt}
>>>

RESPONSE 1:
<<<
{first}
>>>

RESPONSE 2:
<<<
{second}
>>>

Which response is better? Return {{"winner": "1" | "2" | "tie", "reason": "<short>"}}"""


@dataclass
class PairVerdict:
    task_id: str
    winner: str  # "A", "B", "tie" or "inconsistent"
    forward: str  # raw verdict with A shown first
    backward: str  # raw verdict with B shown first
    reason: str = ""


def _ask(judge: Provider, prompt: str, first: str, second: str) -> tuple[str, str]:
    raw = judge.complete(PAIRWISE_TEMPLATE.format(prompt=prompt, first=first, second=second),
                         system=PAIRWISE_SYSTEM)
    try:
        data = extract_json(raw)
        w = str(data.get("winner", "")).strip().lower()
        return (w if w in {"1", "2", "tie"} else "invalid"), str(data.get("reason", ""))
    except ValueError:
        return "invalid", ""


def judge_pair(judge: Provider, task_id: str, prompt: str, a: str, b: str) -> PairVerdict:
    fwd, reason = _ask(judge, prompt, a, b)    # A is "1"
    bwd, _ = _ask(judge, prompt, b, a)         # B is "1"
    map_fwd = {"1": "A", "2": "B", "tie": "tie"}
    map_bwd = {"1": "B", "2": "A", "tie": "tie"}
    v1, v2 = map_fwd.get(fwd), map_bwd.get(bwd)
    if v1 is None or v2 is None or v1 != v2:
        winner = "inconsistent"
    else:
        winner = v1
    return PairVerdict(task_id, winner, fwd, bwd, reason)


@dataclass
class PairwiseSummary:
    a_wins: int
    b_wins: int
    ties: int
    inconsistent: int

    @property
    def total(self) -> int:
        return self.a_wins + self.b_wins + self.ties + self.inconsistent

    @property
    def position_consistency(self) -> float:
        """Share of pairs where the verdict survived swapping the order."""
        return 1 - self.inconsistent / self.total if self.total else float("nan")

    @property
    def a_win_rate(self) -> float:
        """A's win rate over consistent verdicts, ties counted as half."""
        decided = self.a_wins + self.b_wins + self.ties
        return (self.a_wins + 0.5 * self.ties) / decided if decided else float("nan")


def summarise(verdicts: list[PairVerdict]) -> PairwiseSummary:
    count = {"A": 0, "B": 0, "tie": 0, "inconsistent": 0}
    for v in verdicts:
        count[v.winner] += 1
    return PairwiseSummary(count["A"], count["B"], count["tie"], count["inconsistent"])
