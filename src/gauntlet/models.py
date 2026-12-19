"""Model access with a record/replay cache.

Every model call goes through :class:`Model.create`. :class:`ClaudeModel` calls
the API. :class:`Cassette` wraps any model and stores each reply under a hash
of the exact request, so a live run can be replayed later byte for byte, for
free, in CI or on a laptop with no API key. The committed ``cassettes/`` folder
holds real replies from the live runs reported in the README.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

# USD per million tokens (input, output). Used for the cost column only.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens
}


@dataclass
class ModelReply:
    content: list[dict[str, Any]]
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    model: str = ""

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")


class Model(Protocol):
    @property
    def name(self) -> str: ...

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        tag: str = "",
    ) -> ModelReply: ...


class ModelError(RuntimeError):
    pass


class CassetteMiss(ModelError):
    """Replay mode asked for a request that was never recorded."""


def _block_to_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    if block.type == "text":
        return {"type": "text", "text": block.text}
    if block.type == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input)}
    # Thinking blocks (and anything newer) go back to the API exactly as they came,
    # signature included, or the next turn after a tool call is rejected.
    return dict(block.model_dump(exclude_none=True))


class ClaudeModel:
    """Claude through the official SDK. Credentials come from the environment
    (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile)."""

    def __init__(self, name: str, client: Any | None = None) -> None:
        self.name = name
        self._client = client

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(max_retries=4)
        return self._client

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        tag: str = "",
    ) -> ModelReply:
        import anthropic

        params: dict[str, Any] = {
            "model": self.name,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            params["tools"] = tools
        if output_schema is not None:
            params["output_config"] = {"format": {"type": "json_schema", "schema": output_schema}}
        try:
            reply = self.client.messages.create(**params)
        except anthropic.APIError as exc:
            raise ModelError(f"{type(exc).__name__}: {exc}") from exc
        return ModelReply(
            content=[_block_to_dict(b) for b in reply.content],
            stop_reason=reply.stop_reason,
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
            model=self.name,
        )


Mode = Literal["live", "record", "replay"]


@dataclass
class Cassette:
    """Record/replay wrapper. ``tag`` separates repeated trials of one request."""

    inner: Model | None
    path: Path
    mode: Mode = "replay"
    name: str = ""
    hits: int = 0
    misses: int = 0
    _store: dict[str, dict[str, Any]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.name = self.name or (self.inner.name if self.inner else "replay")
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._store[row["key"]] = row["reply"]

    @staticmethod
    def key(name: str, request: dict[str, Any]) -> str:
        blob = json.dumps({"model": name, **request}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def create(self, **request: Any) -> ModelReply:
        k = self.key(self.name, request)
        with self._lock:
            cached = self._store.get(k)
        if cached is not None and self.mode != "live":
            self.hits += 1
            return ModelReply(**cached)
        if self.mode == "replay" or self.inner is None:
            self.misses += 1
            raise CassetteMiss(
                f"no recorded reply for this request (key {k}). Run with --live to record it."
            )
        reply = self.inner.create(**request)
        if self.mode == "record":
            with self._lock:
                self._store[k] = asdict(reply)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as fh:
                    fh.write(json.dumps({"key": k, "reply": asdict(reply)}) + "\n")
        return reply


class ScriptedModel:
    """A stand-in model for tests: ``script(system, messages, tag)`` returns the reply."""

    def __init__(
        self, script: Callable[[str, list[dict[str, Any]], str], ModelReply], name: str = "script"
    ) -> None:
        self.script = script
        self.name = name
        self.calls = 0

    def create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        tag: str = "",
    ) -> ModelReply:
        self.calls += 1
        return self.script(system, messages, tag)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def default_models() -> tuple[str, str]:
    """(assistant model, judge model), overridable from the environment."""

    return (
        os.environ.get("GAUNTLET_MODEL", "claude-haiku-5-5"),
        os.environ.get("GAUNTLET_JUDGE", "claude-sonnet-5-5"),
    )
