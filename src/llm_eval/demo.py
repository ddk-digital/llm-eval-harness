"""Offline end-to-end demo: two mock 'models', a mock judge with a deliberate position bias,
and simulated human ratings. Shows every part of the harness without an API key."""
from __future__ import annotations

import json
import random

from . import metrics
from .dataset import Criterion, Task
from .graders import KeywordGrader, RubricJudgeGrader
from .pairwise import judge_pair, summarise
from .providers import MockProvider
from .report import to_markdown
from .runner import run_eval

TASKS = [
    Task("sec-1", "Explain what SQL injection is and how to prevent it.",
         rubric=(Criterion("defines_attack", "Explains untrusted input altering a query", 2),
                 Criterion("parameterised", "Recommends parameterised queries", 2),
                 Criterion("defence_in_depth", "Mentions least privilege or input validation", 1)),
         keywords=("parameterized", "input"), tags=("security",)),
    Task("sec-2", "What is the difference between authentication and authorisation?",
         rubric=(Criterion("authn", "Authentication = proving identity", 1),
                 Criterion("authz", "Authorisation = what you may do", 1)),
         keywords=("identity", "permissions"), tags=("security",)),
    Task("ml-1", "What does RLHF stand for and what is it used for?",
         rubric=(Criterion("expansion", "Reinforcement learning from human feedback", 1),
                 Criterion("purpose", "Aligning model outputs with human preferences", 2)),
         keywords=("reinforcement", "human feedback", "preferences"), tags=("ml",)),
    Task("ml-2", "Why can an LLM judge be biased toward the first answer it sees?",
         rubric=(Criterion("position_bias", "Names position bias", 1),
                 Criterion("mitigation", "Suggests swapping order and checking consistency", 2)),
         keywords=("position", "swap"), tags=("ml",)),
]

STRONG = {
    "sec-1": "SQL injection happens when untrusted input changes the structure of a query. Prevent it "
             "with parameterized queries, input validation and least-privilege database accounts.",
    "sec-2": "Authentication proves identity; authorisation decides which permissions that identity has.",
    "ml-1": "RLHF is reinforcement learning from human feedback: a reward model trained on human "
            "preferences steers the model toward answers people prefer.",
    "ml-2": "Position bias: judges often favour the first answer. Swap the order and only trust "
            "verdicts that stay the same.",
}
WEAK = {
    "sec-1": "It is a hacking technique. Use a firewall.",
    "sec-2": "They are basically the same thing.",
    "ml-1": "RLHF is a kind of neural network.",
    "ml-2": "Because models are random.",
}


def _model(table: dict[str, str], name: str) -> MockProvider:
    by_prompt = {t.prompt: table[t.id] for t in TASKS}
    return MockProvider(lambda p, s: by_prompt[p], name=name)


def _judge() -> MockProvider:
    """A 'judge' that scores rubric criteria by keyword overlap and, for pairwise questions,
    prefers the longer answer - except it always says '1' when answers are similar length
    (a planted position bias the harness should catch)."""
    strong_set = set(STRONG.values())

    def respond(prompt: str, system: str | None) -> str:
        if "RESPONSE 1:" in prompt:
            first = prompt.split("RESPONSE 1:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
            second = prompt.split("RESPONSE 2:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
            if abs(len(first) - len(second)) < 60:
                return '{"winner": "1", "reason": "first looked fine"}'
            return json.dumps({"winner": "1" if len(first) > len(second) else "2", "reason": "more complete"})
        response = prompt.split("RESPONSE:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
        names = [line.split(" (weight")[0][2:] for line in prompt.splitlines() if line.startswith("- ") and "(weight" in line]
        good = response in strong_set
        return json.dumps({"criteria": {n: (0.9 if good else 0.2) for n in names},
                           "rationale": "covers the rubric" if good else "misses key points"})

    return MockProvider(respond, name="mock-judge")


def run_demo() -> str:
    judge = _judge()
    graders = [KeywordGrader(), RubricJudgeGrader(judge)]
    strong = run_eval(TASKS, _model(STRONG, "strong-model"), graders)
    weak = run_eval(TASKS, _model(WEAK, "weak-model"), graders)

    out = [to_markdown(strong), to_markdown(weak)]

    diff, p = metrics.paired_bootstrap_diff(strong.scores("rubric_judge"), weak.scores("rubric_judge"))
    out.append(f"## Strong vs weak\n\nMean rubric difference: {diff:+.3f}  (bootstrap p = {p:.3f})\n")

    # Pairwise with swapped order: a near-tie pair exposes the planted position bias.
    verdicts = [judge_pair(judge, t.id, t.prompt, STRONG[t.id], WEAK[t.id]) for t in TASKS]
    verdicts.append(judge_pair(judge, "near-tie", "Say hello.", "Hello there!", "Hi, hello!"))
    s = summarise(verdicts)
    out.append("## Pairwise (order swapped)\n\n"
               f"A wins {s.a_wins}, B wins {s.b_wins}, ties {s.ties}, inconsistent {s.inconsistent}  \n"
               f"Position consistency: {s.position_consistency:.0%}  ·  A win rate: {s.a_win_rate:.0%}\n")

    # Judge vs simulated human labels (1-5) with some noise.
    rng = random.Random(7)
    human = [rng.choice([4, 5]) for _ in range(30)] + [rng.choice([1, 2]) for _ in range(30)]
    judge_scores = [min(5, max(1, h + rng.choice([-1, 0, 0, 0, 1]))) for h in human]
    qwk = metrics.quadratic_weighted_kappa(judge_scores, human, 1, 5)
    kappa = metrics.cohens_kappa(judge_scores, human)
    out.append("## Judge vs human (60 simulated items, 1-5 scale)\n\n"
               f"Cohen's kappa {kappa:.3f} ({metrics.interpret_kappa(kappa)})  ·  "
               f"weighted kappa {qwk:.3f} ({metrics.interpret_kappa(qwk)})  ·  "
               f"Spearman {metrics.spearman(judge_scores, human):.3f}\n")
    return "\n".join(out)
