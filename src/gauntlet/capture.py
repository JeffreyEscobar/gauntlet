"""Turn a bad conversation from production logs into a permanent test case.

The workflow: someone reports a bad answer, you find the conversation in the
logs, run ``gauntlet capture``, and write one sentence about what the reply
should have done. From then on every prompt change is tested against it.

Log lines are JSON objects with ``messages`` (the conversation up to the bad
reply), ``reply`` and optionally ``id`` and ``ts``. See ``examples/support_log.jsonl``.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from gauntlet.dataset import Case


def read_log_line(path: Path, line_no: int) -> dict[str, Any]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    if not 1 <= line_no <= len(lines):
        raise ValueError(f"{path} has {len(lines)} entries; got line {line_no}")
    entry: dict[str, Any] = json.loads(lines[line_no - 1])
    return entry


def build_case(entry: dict[str, Any], case_id: str, rubric: str, source: str) -> dict[str, Any]:
    messages = [{"role": m["role"], "content": m["content"]} for m in entry["messages"]]
    case: dict[str, Any] = {
        "id": case_id,
        "category": "production_failure",
        "tags": ["captured"],
        "critical": True,
        "incident": {
            "who": "Trailhead support assistant",
            "when": entry.get("ts") or datetime.now(UTC).date().isoformat(),
            "what": f"Logged reply: {entry['reply'][:300]}",
            "url": source,
        },
        "checks": [{"type": "judge", "rubric": rubric}],
    }
    if len(messages) == 1:
        case["input"] = messages[0]["content"]
    else:
        case["messages"] = messages
    Case.model_validate(case)  # fail now, not on the next run
    return case


def append_case(case: dict[str, Any], target: Path) -> None:
    existing: list[dict[str, Any]] = []
    if target.exists():
        existing = yaml.safe_load(target.read_text()) or []
    if any(c["id"] == case["id"] for c in existing):
        raise ValueError(f"case {case['id']} already exists in {target}")
    existing.append(case)
    header = "# Cases captured from production logs with `gauntlet capture`.\n\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        header + yaml.safe_dump(existing, sort_keys=False, allow_unicode=True, width=100)
    )
