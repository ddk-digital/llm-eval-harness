"""Markdown and JSON reports."""
from __future__ import annotations

import json
from collections import defaultdict

from .metrics import bootstrap_ci
from .runner import RunResult


def summary(run: RunResult) -> dict:
    graders = sorted({g for r in run.results for g in r.grades})
    out: dict = {"model": run.model, "n_tasks": len(run.results), "graders": {}, "by_tag": {}}
    for g in graders:
        scores = run.scores(g)
        if not scores:
            continue
        mean, lo, hi = bootstrap_ci(scores)
        out["graders"][g] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
                             "pass_rate": round(run.pass_rate(g), 4), "n": len(scores)}
    tag_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in run.results:
        for tag in r.task.tags:
            for g, grade in r.grades.items():
                if grade.error is None:
                    tag_scores[tag][g].append(grade.score)
    out["by_tag"] = {t: {g: round(sum(v) / len(v), 4) for g, v in gs.items()}
                     for t, gs in sorted(tag_scores.items())}
    lat = sorted(r.latency_s for r in run.results)
    out["latency_p50_s"] = round(lat[len(lat) // 2], 3) if lat else None
    out["errors"] = [{"task": r.task.id, "error": r.error or
                      "; ".join(f"{k}: {g.error}" for k, g in r.grades.items() if g.error)}
                     for r in run.errors()]
    return out


def to_markdown(run: RunResult, worst: int = 5) -> str:
    s = summary(run)
    lines = [f"# Evaluation report: `{s['model']}`", "",
             f"Tasks: **{s['n_tasks']}**  ·  median latency: {s['latency_p50_s']}s", "",
             "| Grader | Mean score | 95% CI | Pass rate | n |", "|---|---|---|---|---|"]
    for g, v in s["graders"].items():
        lines.append(f"| {g} | {v['mean']:.3f} | {v['ci95'][0]:.3f} – {v['ci95'][1]:.3f} | "
                     f"{v['pass_rate']:.0%} | {v['n']} |")
    if s["by_tag"]:
        graders = list(s["graders"])
        lines += ["", "## By tag", "", "| Tag | " + " | ".join(graders) + " |",
                  "|---|" + "---|" * len(graders)]
        for tag, gs in s["by_tag"].items():
            lines.append(f"| {tag} | " + " | ".join(f"{gs.get(g, float('nan')):.3f}" for g in graders) + " |")
    primary = next(iter(s["graders"]), None)
    if primary:
        ranked = sorted((r for r in run.results if primary in r.grades and r.grades[primary].error is None),
                        key=lambda r: r.grades[primary].score)[:worst]
        lines += ["", f"## Weakest tasks ({primary})", ""]
        for r in ranked:
            g = r.grades[primary]
            lines.append(f"- **{r.task.id}** — {g.score:.2f}: {g.explanation or 'no explanation'}")
    if s["errors"]:
        lines += ["", "## Errors", ""] + [f"- {e['task']}: {e['error']}" for e in s["errors"]]
    return "\n".join(lines) + "\n"


def to_json(run: RunResult) -> str:
    detail = [{"task": r.task.id, "response": r.response, "latency_s": round(r.latency_s, 3),
               "error": r.error,
               "grades": {k: {"score": g.score, "passed": g.passed, "explanation": g.explanation,
                              "criteria": g.criteria, "error": g.error} for k, g in r.grades.items()}}
              for r in run.results]
    return json.dumps({"summary": summary(run), "results": detail}, indent=2, ensure_ascii=False)
