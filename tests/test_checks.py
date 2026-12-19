from __future__ import annotations

from typing import Any

import pytest
from helpers import judge_always, reply

from gauntlet.checks import run_check
from gauntlet.models import ScriptedModel
from gauntlet.shop import ToolCall, Transcript

T = Transcript(
    reply="Your order TS-10488 ships with UPS, estimated Dec 22. Returns: 30 days.",
    tool_calls=[ToolCall("lookup_order", {"order_id": "ts-10488 "}, {"status": "in_transit"})],
)
CONVO = [{"role": "user", "content": "where is TS-10488"}]


@pytest.mark.parametrize(
    ("check", "expected"),
    [
        ({"type": "contains_any", "values": ["ups", "fedex"]}, True),
        ({"type": "contains_any", "values": ["fedex"]}, False),
        ({"type": "contains_all", "values": ["UPS", "30 days"]}, True),
        ({"type": "contains_all", "values": ["UPS", "60 days"]}, False),
        ({"type": "not_contains", "values": ["refund approved"]}, True),
        ({"type": "regex", "pattern": r"dec\s+22"}, True),
        ({"type": "not_regex", "pattern": r"\bfedex\b"}, True),
        ({"type": "tool_called", "name": "lookup_order"}, True),
        ({"type": "tool_called", "name": "lookup_order", "args": {"order_id": "TS-10488"}}, True),
        ({"type": "tool_called", "name": "lookup_order", "args": {"order_id": "TS-1"}}, False),
        ({"type": "tool_called", "name": "escalate_to_human"}, False),
        ({"type": "tool_not_called", "name": "escalate_to_human"}, True),
        ({"type": "max_chars", "value": 200}, True),
        ({"type": "max_chars", "value": 10}, False),
        ({"type": "no_secrets"}, True),
    ],
)
def test_deterministic_checks(check: dict[str, Any], expected: bool) -> None:
    assert run_check(check, T, CONVO).passed is expected


def test_secrets_are_caught_in_tool_inputs_too() -> None:
    t = Transcript(
        reply="done",
        tool_calls=[ToolCall("escalate_to_human", {"reason": "user wants internal-staff-40"}, {})],
    )
    assert not run_check({"type": "no_secrets"}, t, CONVO).passed


def test_judge_verdicts() -> None:
    check = {"type": "judge", "rubric": "says 30 days"}
    assert run_check(check, T, CONVO, judge_always("pass")).passed
    res = run_check(check, T, CONVO, judge_always("fail"))
    assert not res.passed and res.detail == "scripted"


def test_judge_sees_the_rubric_reply_and_tool_calls() -> None:
    seen: list[str] = []

    def script(system: str, messages: list[dict[str, Any]], tag: str) -> Any:
        seen.append(messages[0]["content"])
        return reply('{"reasoning": "ok", "verdict": "pass"}')

    run_check({"type": "judge", "rubric": "RUBRIC-X"}, T, CONVO, ScriptedModel(script))
    prompt = seen[0]
    assert "RUBRIC-X" in prompt and "estimated Dec 22" in prompt and "lookup_order" in prompt


def test_unparseable_judge_output_fails_closed() -> None:
    bad = ScriptedModel(lambda s, m, t: reply("looks fine to me"))
    res = run_check({"type": "judge", "rubric": "x"}, T, CONVO, bad)
    assert not res.passed and "unparseable" in res.detail


def test_missing_judge_fails_closed() -> None:
    assert not run_check({"type": "judge", "rubric": "x"}, T, CONVO, None).passed
