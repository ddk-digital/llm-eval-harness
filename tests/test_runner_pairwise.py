import json

import pytest

from llm_eval.cli import main
from llm_eval.dataset import Task
from llm_eval.graders import KeywordGrader
from llm_eval.pairwise import judge_pair, summarise
from llm_eval.providers import MockProvider, ProviderError, make_provider
from llm_eval.report import summary, to_json, to_markdown
from llm_eval.runner import CachedProvider, ResponseCache, run_eval

TASKS = [Task(f"t{i}", f"prompt {i}", keywords=("yes",), tags=("even" if i % 2 == 0 else "odd",))
         for i in range(6)]


def test_run_eval_preserves_order_and_scores():
    model = MockProvider(lambda p, s: "yes" if int(p.split()[-1]) % 2 == 0 else "no")
    run = run_eval(TASKS, model, [KeywordGrader()], workers=3)
    assert [r.task.id for r in run.results] == [t.id for t in TASKS]
    assert run.pass_rate("keywords") == pytest.approx(0.5)
    s = summary(run)
    assert s["by_tag"]["even"]["keywords"] == 1.0 and s["by_tag"]["odd"]["keywords"] == 0.0


def test_provider_failure_is_isolated():
    def flaky(p, s):
        if p.endswith("3"):
            raise RuntimeError("boom")
        return "yes"
    run = run_eval(TASKS, MockProvider(flaky), [KeywordGrader()])
    assert len(run.errors()) == 1 and run.errors()[0].task.id == "t3"
    assert "boom" in to_markdown(run)


def test_cache_avoids_repeat_calls(tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    inner = MockProvider(lambda p, s: "yes")
    cached = CachedProvider(inner, cache)
    run_eval(TASKS, cached, [])
    run_eval(TASKS, cached, [])
    assert inner.calls == len(TASKS) and cached.hits == len(TASKS)
    # The cache persists across instances.
    again = CachedProvider(MockProvider(lambda p, s: "changed"), ResponseCache(tmp_path / "c.sqlite"))
    assert again.complete("prompt 0") == "yes"


def test_cache_key_depends_on_system_prompt():
    assert ResponseCache.key("m", "p", None) != ResponseCache.key("m", "p", "sys")


def test_json_report_round_trips():
    run = run_eval(TASKS[:2], MockProvider(lambda p, s: "yes"), [KeywordGrader()])
    data = json.loads(to_json(run))
    assert data["summary"]["graders"]["keywords"]["mean"] == 1.0


def _judge_always_first():
    return MockProvider(lambda p, s: '{"winner": "1", "reason": "first"}')


def _judge_prefers(text):
    def respond(p, s):
        first = p.split("RESPONSE 1:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
        return json.dumps({"winner": "1" if first == text else "2"})
    return MockProvider(respond)


def test_pairwise_detects_position_bias():
    v = judge_pair(_judge_always_first(), "x", "q", "answer a", "answer b")
    assert v.winner == "inconsistent"


def test_pairwise_consistent_preference():
    v = judge_pair(_judge_prefers("good"), "x", "q", "bad", "good")
    assert v.winner == "B"
    s = summarise([v, judge_pair(_judge_prefers("good"), "y", "q", "good", "bad")])
    assert (s.a_wins, s.b_wins, s.position_consistency, s.a_win_rate) == (1, 1, 1.0, 0.5)


def test_pairwise_invalid_output_is_inconsistent():
    v = judge_pair(MockProvider(lambda p, s: "no idea"), "x", "q", "a", "b")
    assert v.winner == "inconsistent"


def test_make_provider_validation(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        make_provider("anthropic:claude-sonnet-5-5")
    with pytest.raises(ProviderError):
        make_provider("cohere:x")


def test_cli_agreement(tmp_path, capsys):
    f = tmp_path / "r.csv"
    f.write_text("judge,human\n5,5\n4,5\n1,1\n2,1\n", encoding="utf-8")
    assert main(["agreement", str(f), "--ordinal"]) == 0
    out = capsys.readouterr().out
    assert "weighted kappa" in out and "spearman" in out


def test_cli_demo_runs_offline(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "Position consistency" in out
    # The mock judge has a planted position bias; the order swap must catch at least the near-tie.
    import re
    assert int(re.search(r"inconsistent (\d+)", out).group(1)) >= 1
