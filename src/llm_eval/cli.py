"""Command line interface.

    llm-eval run tasks.jsonl --model anthropic:claude-sonnet-5-5 --judge anthropic:claude-opus-5-5
    llm-eval agreement ratings.csv --a judge --b human --ordinal
    llm-eval demo
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from . import metrics
from .dataset import load_tasks
from .graders import GRADERS, RubricJudgeGrader
from .providers import make_provider
from .report import to_json, to_markdown
from .runner import CachedProvider, ResponseCache, run_eval


def cmd_run(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.tasks)
    cache = ResponseCache(args.cache)
    model = CachedProvider(make_provider(args.model), cache)
    graders = [GRADERS[name]() for name in args.graders]
    if args.judge:
        graders.append(RubricJudgeGrader(CachedProvider(make_provider(args.judge), cache)))
    run = run_eval(tasks, model, graders, workers=args.workers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(to_markdown(run), encoding="utf-8")
    (out / "results.json").write_text(to_json(run), encoding="utf-8")
    print(to_markdown(run))
    print(f"Wrote {out / 'report.md'} and {out / 'results.json'} (cache hits: {model.hits})")
    return 1 if run.errors() and args.strict else 0


def cmd_agreement(args: argparse.Namespace) -> int:
    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    a = [r[args.a] for r in rows]
    b = [r[args.b] for r in rows]
    print(f"items: {len(rows)}")
    print(f"percent agreement: {metrics.percent_agreement(a, b):.3f}")
    k = metrics.cohens_kappa(a, b)
    print(f"cohen's kappa:     {k:.3f} ({metrics.interpret_kappa(k)})")
    if args.ordinal:
        ai, bi = [int(x) for x in a], [int(x) for x in b]
        qwk = metrics.quadratic_weighted_kappa(ai, bi)
        print(f"weighted kappa:    {qwk:.3f} ({metrics.interpret_kappa(qwk)})")
        print(f"spearman rho:      {metrics.spearman(ai, bi):.3f}")
    return 0


def cmd_demo(_: argparse.Namespace) -> int:
    from .demo import run_demo
    print(run_demo())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="evaluate a model on a JSONL task set")
    r.add_argument("tasks")
    r.add_argument("--model", required=True, help="anthropic:<model> or openai:<model>")
    r.add_argument("--judge", help="judge model for rubric grading")
    r.add_argument("--graders", nargs="*", default=[], choices=sorted(GRADERS))
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--cache", default=".llm_eval_cache.sqlite")
    r.add_argument("--out", default="eval_out")
    r.add_argument("--strict", action="store_true", help="exit 1 if any task errored")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("agreement", help="judge-vs-human agreement from a CSV")
    a.add_argument("csv")
    a.add_argument("--a", default="judge")
    a.add_argument("--b", default="human")
    a.add_argument("--ordinal", action="store_true", help="labels are integer scores")
    a.set_defaults(func=cmd_agreement)

    d = sub.add_parser("demo", help="offline demo with mock models, no API key needed")
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
