"""Evaluation tasks and rubrics, loaded from JSONL."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Criterion:
    """One rubric line, e.g. 'Cites the correct statute' worth 2 points."""

    name: str
    description: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"criterion {self.name!r} must have a positive weight")


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    reference: str | None = None
    rubric: tuple[Criterion, ...] = ()
    keywords: tuple[str, ...] = ()
    pattern: str | None = None
    tags: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def max_points(self) -> float:
        return sum(c.weight for c in self.rubric)


class DatasetError(ValueError):
    pass


def _parse_task(raw: dict, line_no: int) -> Task:
    for key in ("id", "prompt"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise DatasetError(f"line {line_no}: missing or empty '{key}'")
    rubric = tuple(
        Criterion(c["name"], c.get("description", c["name"]), float(c.get("weight", 1.0)))
        for c in raw.get("rubric", [])
    )
    return Task(
        id=raw["id"],
        prompt=raw["prompt"],
        reference=raw.get("reference"),
        rubric=rubric,
        keywords=tuple(raw.get("keywords", [])),
        pattern=raw.get("pattern"),
        tags=tuple(raw.get("tags", [])),
        metadata=raw.get("metadata", {}),
    )


def load_tasks(path: str | Path) -> list[Task]:
    """Load tasks from a JSONL file. Blank lines and lines starting with // are skipped."""
    tasks: list[Task] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"line {line_no}: invalid JSON ({exc.msg})") from exc
            task = _parse_task(raw, line_no)
            if task.id in seen:
                raise DatasetError(f"line {line_no}: duplicate task id {task.id!r}")
            seen.add(task.id)
            tasks.append(task)
    if not tasks:
        raise DatasetError(f"{path}: no tasks found")
    return tasks
