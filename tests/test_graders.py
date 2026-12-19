import json

import pytest

from llm_eval.dataset import Criterion, DatasetError, Task, load_tasks
from llm_eval.graders import (ExactMatchGrader, KeywordGrader, RegexGrader, RubricJudgeGrader,
                              extract_json)
from llm_eval.providers import MockProvider

TASK = Task("t1", "What is 2+2?", reference="Four.", keywords=("four",), pattern=r"\b4\b|four",
            rubric=(Criterion("correct", "Gives 4", 3), Criterion("concise", "One sentence", 1)))


def test_exact_match_normalises_case_and_punctuation():
    assert ExactMatchGrader().grade(TASK, "  four ").passed
    assert not ExactMatchGrader().grade(TASK, "five").passed


def test_regex_and_keywords():
    assert RegexGrader().grade(TASK, "The answer is 4").passed
    g = KeywordGrader().grade(Task("k", "p", keywords=("alpha", "beta")), "Alpha only")
    assert g.score == 0.5 and "beta" in g.explanation


def test_keyword_grader_uses_word_boundaries():
    g = KeywordGrader().grade(Task("k", "p", keywords=("cat",)), "concatenate")
    assert g.score == 0.0


def test_extract_json_tolerates_fences_and_braces_in_strings():
    raw = 'Sure!\n```json\n{"criteria": {"a": 1}, "rationale": "uses {braces}"}\n```'
    assert extract_json(raw)["rationale"] == "uses {braces}"


def test_rubric_judge_weighted_score():
    judge = MockProvider(lambda p, s: json.dumps({"criteria": {"correct": 1.0, "concise": 0.0},
                                                  "rationale": "right but wordy"}))
    g = RubricJudgeGrader(judge).grade(TASK, "4")
    assert g.score == pytest.approx(0.75)  # (1*3 + 0*1) / 4
    assert g.passed and g.criteria == {"correct": 1.0, "concise": 0.0}


@pytest.mark.parametrize("reply", [
    "I think it's good",                                   # no JSON
    '{"criteria": {"correct": 1.0}}',                      # missing criterion
    '{"criteria": {"correct": 1.5, "concise": 0}}',        # out of range
])
def test_rubric_judge_rejects_bad_output(reply):
    g = RubricJudgeGrader(MockProvider(lambda p, s: reply)).grade(TASK, "4")
    assert g.error is not None and not g.passed


def test_judge_prompt_contains_rubric_and_reference():
    prompt = RubricJudgeGrader(MockProvider({})).build_prompt(TASK, "4")
    assert "correct (weight 3)" in prompt and "REFERENCE ANSWER" in prompt


def test_load_tasks(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text('// comment\n{"id": "a", "prompt": "p", "rubric": [{"name": "x", "weight": 2}]}\n\n',
                 encoding="utf-8")
    tasks = load_tasks(f)
    assert tasks[0].max_points == 2


@pytest.mark.parametrize("content", [
    '{"id": "a"}\n',                                     # missing prompt
    '{"id": "a", "prompt": "p"}\n{"id": "a", "prompt": "q"}\n',  # duplicate id
    "not json\n",
    "",
])
def test_load_tasks_errors(tmp_path, content):
    f = tmp_path / "t.jsonl"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(DatasetError):
        load_tasks(f)


def test_criterion_rejects_non_positive_weight():
    with pytest.raises(ValueError):
        Criterion("x", "y", 0)
