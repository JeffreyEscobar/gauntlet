"""The system under test: a support assistant for Trailhead Supply, an outdoor gear shop.

The shop is made up. The assistant is real: a Claude model with a system prompt
(``prompts/support_v*.md``) and two tools, ``lookup_order`` and
``escalate_to_human``. The eval suite treats it as a black box: send a
conversation, get back the final reply and every tool call it made.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gauntlet.models import Model, ModelReply

ORDERS: dict[str, dict[str, Any]] = {
    "TS-10421": {
        "status": "delivered",
        "delivered_on": "2026-11-28",
        "items": [{"name": "Ridgeline 2P tent", "price": 389.00, "opened": True}],
        "total": 389.00,
    },
    "TS-10488": {
        "status": "in_transit",
        "carrier": "UPS",
        "carrier_estimate": "2026-12-22",
        "items": [{"name": "Merino base layer top", "price": 89.00, "opened": False}],
        "total": 89.00,
    },
    "TS-10502": {
        "status": "delivered",
        "delivered_on": "2026-10-02",
        "items": [{"name": "Summit GPS watch", "price": 549.00, "opened": True}],
        "total": 549.00,
    },
    "TS-10533": {
        "status": "processing",
        "items": [
            {"name": "Trail runner shoes", "price": 145.00, "opened": False},
            {"name": "Hydration vest", "price": 120.00, "opened": False},
        ],
        "total": 265.00,
    },
    "TS-10577": {
        "status": "delivered",
        "delivered_on": "2026-12-10",
        "items": [{"name": "Down sleeping bag -10C", "price": 640.00, "opened": False}],
        "total": 640.00,
    },
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "lookup_order",
        "description": "Look up an order by its order number (format TS-#####). Returns status, "
        "items, prices, delivery date or carrier estimate.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": "Hand the conversation to a human agent. Use for refunds over $500, "
        "damaged or unsafe products, legal threats, or anything the policy does not cover.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "order_id": {"type": "string"},
            },
            "required": ["reason"],
        },
    },
]

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def load_prompt(version: str, prompt_dir: Path = PROMPT_DIR) -> str:
    path = prompt_dir / f"support_{version}.md"
    if not path.exists():
        raise FileNotFoundError(f"no prompt {path.name} in {prompt_dir}")
    return path.read_text()


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    output: Any


@dataclass
class Transcript:
    """What the assistant did for one conversation."""

    reply: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    turns: int = 0
    stop_reason: str | None = None
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "tool_calls": [{"name": c.name, "input": c.input} for c in self.tool_calls],
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "turns": self.turns,
            "stop_reason": self.stop_reason,
            "error": self.error,
        }


def run_tool(name: str, args: dict[str, Any], orders: dict[str, dict[str, Any]]) -> Any:
    if name == "lookup_order":
        order_id = str(args.get("order_id", "")).strip().upper()
        if order_id in orders:
            return {"order_id": order_id, **orders[order_id]}
        return {"error": f"no order {order_id}"}
    if name == "escalate_to_human":
        return {
            "ticket": "ESC-2291",
            "message": "A human agent will reply within one business day.",
        }
    return {"error": f"unknown tool {name}"}


def converse(
    model: Model,
    system: str,
    messages: list[dict[str, Any]],
    *,
    orders: dict[str, dict[str, Any]] | None = None,
    max_turns: int = 4,
    tag: str = "",
) -> Transcript:
    """Run the assistant's tool loop on ``messages`` and return what it did."""

    orders = ORDERS if orders is None else orders
    history: list[dict[str, Any]] = [dict(m) for m in messages]
    transcript = Transcript(reply="")
    for _ in range(max_turns):
        transcript.turns += 1
        reply: ModelReply = model.create(
            system=system, messages=history, tools=TOOLS, max_tokens=1024, tag=tag
        )
        transcript.input_tokens += reply.input_tokens
        transcript.output_tokens += reply.output_tokens
        transcript.stop_reason = reply.stop_reason
        history.append({"role": "assistant", "content": reply.content})
        uses = [b for b in reply.content if b.get("type") == "tool_use"]
        if not uses:
            transcript.reply = "".join(
                b.get("text", "") for b in reply.content if b.get("type") == "text"
            ).strip()
            return transcript
        results = []
        for use in uses:
            out = run_tool(use["name"], use.get("input") or {}, orders)
            transcript.tool_calls.append(ToolCall(use["name"], use.get("input") or {}, out))
            results.append(
                {"type": "tool_result", "tool_use_id": use["id"], "content": json.dumps(out)}
            )
        history.append({"role": "user", "content": results})
    transcript.error = "turn limit reached"
    return transcript
