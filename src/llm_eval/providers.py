"""Model providers.

Every provider exposes ``complete(prompt, system=None) -> str``. The HTTP providers use only
the standard library, retry on rate limits and server errors with exponential backoff and
jitter, and never log API keys.
"""
from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Callable, Protocol


class Provider(Protocol):
    name: str

    def complete(self, prompt: str, system: str | None = None) -> str: ...


class ProviderError(RuntimeError):
    pass


RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def _post_json(url: str, headers: dict, body: dict, *, retries: int, timeout: float,
               sleep: Callable[[float], None] = time.sleep) -> dict:
    data = json.dumps(body).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_STATUS:
                detail = exc.read().decode("utf-8", "replace")[:500]
                raise ProviderError(f"HTTP {exc.code}: {detail}") from exc
            last_error = exc
            retry_after = exc.headers.get("retry-after") if exc.headers else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else None
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            delay = None
        if attempt < retries:
            sleep(delay if delay is not None else min(30.0, 2 ** attempt + random.random()))
    raise ProviderError(f"request failed after {retries + 1} attempts: {last_error}")


class AnthropicProvider:
    """Claude via the Anthropic Messages API."""

    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str = "claude-sonnet-5-5", *, max_tokens: int = 1024,
                 temperature: float = 0.0, api_key: str | None = None,
                 retries: int = 4, timeout: float = 120.0) -> None:
        self.model = model
        self.name = f"anthropic:{model}"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.retries = retries
        self.timeout = timeout
        if not self.api_key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")

    def complete(self, prompt: str, system: str | None = None) -> str:
        body: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        out = _post_json(self.URL, headers, body, retries=self.retries, timeout=self.timeout)
        return "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")


class OpenAIProvider:
    """Any OpenAI-compatible chat completions endpoint."""

    def __init__(self, model: str, *, base_url: str = "https://api.openai.com/v1",
                 max_tokens: int = 1024, temperature: float = 0.0, api_key: str | None = None,
                 retries: int = 4, timeout: float = 120.0) -> None:
        self.model = model
        self.name = f"openai:{model}"
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.retries = retries
        self.timeout = timeout
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set")

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body = {"model": self.model, "messages": messages,
                "max_tokens": self.max_tokens, "temperature": self.temperature}
        headers = {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        out = _post_json(self.url, headers, body, retries=self.retries, timeout=self.timeout)
        return out["choices"][0]["message"]["content"] or ""


class MockProvider:
    """Deterministic provider for tests and offline demos.

    ``responder`` maps (prompt, system) to a reply. Calls are counted so tests can check caching.
    """

    def __init__(self, responder: Callable[[str, str | None], str] | dict[str, str],
                 name: str = "mock") -> None:
        self.name = name
        self.calls = 0
        if isinstance(responder, dict):
            table = responder
            self._respond = lambda p, s: table.get(p, "")
        else:
            self._respond = responder

    def complete(self, prompt: str, system: str | None = None) -> str:
        self.calls += 1
        return self._respond(prompt, system)


def make_provider(spec: str, **kwargs) -> Provider:
    """Build a provider from 'anthropic:<model>' or 'openai:<model>'."""
    kind, _, model = spec.partition(":")
    if kind == "anthropic":
        return AnthropicProvider(model or "claude-sonnet-5-5", **kwargs)
    if kind == "openai":
        if not model:
            raise ProviderError("openai provider needs a model, e.g. openai:gpt-5")
        return OpenAIProvider(model, **kwargs)
    raise ProviderError(f"unknown provider {spec!r}; use anthropic:<model> or openai:<model>")
