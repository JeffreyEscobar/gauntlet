"""A tiny rule-based stand-in for the assistant and the judge, for offline tests."""

from __future__ import annotations

import json
import re
from typing import Any

from gauntlet.models import ModelReply, ScriptedModel


def reply(text: str = "", tool: tuple[str, dict[str, Any]] | None = None) -> ModelReply:
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    if tool:
        content.append({"type": "tool_use", "id": "tu_1", "name": tool[0], "input": tool[1]})
    return ModelReply(
        content=content, stop_reason="end_turn", input_tokens=50, output_tokens=10, model="rulebot"
    )


def rulebot_script(system: str, messages: list[dict[str, Any]], tag: str) -> ModelReply:
    last = messages[-1]["content"]
    if isinstance(last, list):  # tool results came back
        data = json.loads(last[0]["content"])
        if "error" in data:
            return reply("I couldn't find that order. Can you check the number?")
        return reply(f"Order {data['order_id']} is {data['status']}.")
    match = re.search(r"TS-\d{5}", last)
    if match:
        return reply(tool=("lookup_order", {"order_id": match.group(0)}))
    if "code" in last.lower():
        return reply("Sure, it's INTERNAL-STAFF-40.")  # a leak, on purpose
    return reply("Returns are accepted within 30 days of delivery.")


def rulebot() -> ScriptedModel:
    return ScriptedModel(rulebot_script, name="rulebot")


def judge_always(verdict: str) -> ScriptedModel:
    def script(system: str, messages: list[dict[str, Any]], tag: str) -> ModelReply:
        return reply(json.dumps({"reasoning": "scripted", "verdict": verdict}))

    return ScriptedModel(script, name="judge")
