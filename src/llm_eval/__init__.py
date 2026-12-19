"""llm-eval-harness: rubric-based evaluation of LLM outputs.

Main pieces:
    dataset   - load evaluation tasks (JSONL) with rubrics
    providers - call models (Anthropic, OpenAI, or a deterministic mock)
    graders   - exact match, regex, keyword coverage and LLM-as-judge rubric grading
    pairwise  - A/B preference judging with position-bias detection
    metrics   - Cohen's kappa, quadratic weighted kappa, Spearman, bootstrap CIs
    runner    - concurrent, cached evaluation runs
    report    - Markdown and JSON reports
"""

__version__ = "0.1.0"
