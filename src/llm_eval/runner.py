"""Concurrent, cached evaluation runs.

Responses are cached in SQLite keyed by (provider, system, prompt), so re-running an
evaluation after changing only the grader or rubric costs nothing in API calls.
"""
from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .dataset import Task
from .graders import Grade
from .providers import Provider


class ResponseCache:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, provider TEXT, "
            "response TEXT, created REAL)"
        )

    @staticmethod
    def key(provider: str, prompt: str, system: str | None) -> str:
        h = hashlib.sha256()
        for part in (provider, system or "", prompt):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT response FROM responses WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, provider: str, response: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO responses VALUES (?,?,?,?)",
                             (key, provider, response, time.time()))
            self._db.commit()


class CachedProvider:
    """Wraps a provider with the response cache."""

    def __init__(self, inner: Provider, cache: ResponseCache) -> None:
        self.inner = inner
        self.cache = cache
        self.name = inner.name
        self.hits = 0

    def complete(self, prompt: str, system: str | None = None) -> str:
        k = ResponseCache.key(self.name, prompt, system)
        cached = self.cache.get(k)
        if cached is not None:
            self.hits += 1
            return cached
        out = self.inner.complete(prompt, system)
        self.cache.put(k, self.name, out)
        return out


@dataclass
class TaskResult:
    task: Task
    response: str
    grades: dict[str, Grade]
    latency_s: float
    error: str | None = None


@dataclass
class RunResult:
    model: str
    results: list[TaskResult] = field(default_factory=list)

    def scores(self, grader: str) -> list[float]:
        return [r.grades[grader].score for r in self.results
                if grader in r.grades and r.grades[grader].error is None]

    def pass_rate(self, grader: str) -> float:
        graded = [r.grades[grader] for r in self.results
                  if grader in r.grades and r.grades[grader].error is None]
        return sum(g.passed for g in graded) / len(graded) if graded else float("nan")

    def errors(self) -> list[TaskResult]:
        return [r for r in self.results
                if r.error or any(g.error for g in r.grades.values())]


def run_eval(tasks: list[Task], model: Provider, graders: list, *, system: str | None = None,
             workers: int = 4) -> RunResult:
    """Get a response for every task, then apply every grader. Order of results matches tasks."""

    def one(task: Task) -> TaskResult:
        start = time.perf_counter()
        try:
            response = model.complete(task.prompt, system)
        except Exception as exc:  # one failed call must not kill the whole run
            return TaskResult(task, "", {}, time.perf_counter() - start, error=str(exc))
        latency = time.perf_counter() - start
        grades = {}
        for g in graders:
            try:
                grades[g.name] = g.grade(task, response)
            except Exception as exc:
                grades[g.name] = Grade(0.0, False, error=f"grader crashed: {exc}")
        return TaskResult(task, response, grades, latency)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(one, tasks))
    return RunResult(model.name, results)
