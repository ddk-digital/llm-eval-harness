# llm-eval-harness

**Rubric-based LLM evaluation that tells you whether to trust the judge.**

Most "LLM-as-judge" scripts give you a number. This harness also tells you how much that number is worth:
confidence intervals on every score, a position-bias check on every A/B comparison, and agreement
statistics (Cohen's kappa, quadratic weighted kappa, Spearman) between the AI judge and human raters.

Pure Python standard library, no heavy dependencies. Works with Claude, any OpenAI-compatible API, or a fully offline mock.

```mermaid
flowchart LR
    T[tasks.jsonl<br/>prompts + weighted rubrics] --> R[Runner<br/>concurrent + SQLite cache]
    M[Model under test<br/>Claude / OpenAI / mock] --> R
    R --> G1[Deterministic graders<br/>exact · regex · keywords]
    R --> G2[Rubric judge<br/>strict JSON, validated]
    J[Judge model] --> G2
    G1 --> S[Report<br/>mean · 95% bootstrap CI · by tag · weakest tasks]
    G2 --> S
    J --> P[Pairwise A/B<br/>judged twice, order swapped]
    P --> B[Position consistency<br/>win rate]
    H[Human ratings] --> K[Agreement<br/>kappa · weighted kappa · Spearman]
    G2 --> K
```

## Why this exists

When I worked on AI training contracts (RLHF preference ranking, rubric grading, annotation), the hard
part was never producing a score. It was knowing whether the score was right. This project automates
the checks I used to do by hand:

| Problem | What the harness does |
|---|---|
| A judge prefers whichever answer it reads first | Every A/B pair is judged twice with the order swapped. Verdicts that flip are recorded as **inconsistent**, not counted as wins. |
| A judge returns malformed or out-of-range output | Judge JSON is parsed and validated per criterion. Bad output is an **error**, never a silent 0. |
| "Model A scored 0.82, model B 0.79" on 40 tasks | Bootstrap 95% CIs and a paired bootstrap test show whether the gap is real. |
| Is the AI judge as good as a human? | Cohen's kappa (labels), quadratic weighted kappa (1–5 scales) and Spearman, with Landis & Koch interpretation. |
| Re-running costs money | Responses are cached in SQLite by (model, system prompt, prompt). Change a rubric and re-grade for free. |
| One API failure kills a 500-task run | Failures are isolated per task, retried with exponential backoff, and listed in the report. |

## Quick start

```bash
pip install -e ".[dev]"
llm-eval demo            # offline: two mock models, a deliberately biased mock judge, simulated humans
pytest -q                # 39 tests
```

The demo plants a position bias in the mock judge. The harness catches it:

```
## Pairwise (order swapped)
A wins 3, B wins 0, ties 0, inconsistent 2
Position consistency: 60%  ·  A win rate: 100%
```

### Evaluate a real model

```bash
export ANTHROPIC_API_KEY=...
llm-eval run examples/tasks.jsonl \
    --model anthropic:claude-sonnet-5-5 \
    --judge anthropic:claude-opus-5-5 \
    --graders keywords regex \
    --out eval_out
```

This writes `eval_out/report.md` (summary, by-tag table, weakest tasks, errors) and `eval_out/results.json` (every response and per-criterion score).

### Measure judge–human agreement

```bash
llm-eval agreement examples/ratings.csv --ordinal
```
```
items: 12
percent agreement: 0.583
cohen's kappa:     0.474 (moderate)
weighted kappa:    0.901 (almost perfect)
spearman rho:      0.889
```

Exact agreement is only 58%, but weighted kappa is 0.90: the judge is rarely more than one point off.
That distinction matters when you decide whether a judge can replace human review.

## Task format

One JSON object per line:

```json
{"id": "sec-sqli",
 "prompt": "Explain SQL injection to a junior developer and how to prevent it.",
 "tags": ["security"],
 "keywords": ["parameterized", "input"],
 "rubric": [
   {"name": "defines_attack", "description": "Untrusted input changes the query structure", "weight": 2},
   {"name": "parameterised",  "description": "Recommends prepared statements",              "weight": 2},
   {"name": "defence_in_depth","description": "Least privilege, validation or an ORM",       "weight": 1}]}
```

Optional fields: `reference` (for exact match and judge guidance), `pattern` (regex), `tags`, `metadata`.

## Project layout

```
src/llm_eval/
  dataset.py    tasks + weighted rubric criteria, strict JSONL validation
  providers.py  Anthropic + OpenAI-compatible HTTP clients (stdlib), retries/backoff, mock provider
  graders.py    exact / regex / keyword graders, rubric LLM-judge with validated JSON
  pairwise.py   order-swapped A/B judging, position consistency, win rate
  metrics.py    kappa, weighted kappa, Spearman, bootstrap CI, paired bootstrap test
  runner.py     thread-pool runner, per-task failure isolation, SQLite response cache
  report.py     Markdown + JSON reports
  cli.py        `llm-eval run | agreement | demo`
tests/          39 tests, no network
```

## Design decisions

- **No numpy / pandas.** The statistics are short and implemented from their definitions, so they can be read and checked line by line.
- **Temperature 0 by default** for both model and judge, so runs are as reproducible as the API allows; the cache makes them exactly reproducible.
- **The judge never sees which model wrote a response**, and the system prompt tells it to ignore length and order.
- **Ties count as half a win** in win rates; inconsistent pairs are excluded and reported separately.

## Limitations and next steps

- Bootstrap CIs assume tasks are independent samples; clustered task sets need a block bootstrap.
- Krippendorff's alpha for more than two raters is not implemented yet.
- Judges can share blind spots with the model under test; using a judge from a different model family is a good default.

## License

MIT
