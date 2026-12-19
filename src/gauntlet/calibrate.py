"""How far can the judge be trusted? Measure it against hand labels.

``evals/judge_labels.yaml`` holds replies that a person graded by hand against
a rubric. The judge grades the same replies, and the agreement (accuracy and
Cohen's kappa) says whether its verdicts mean anything. A judge that agrees
with people less than about 80% of the time should not gate a release.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from gauntlet.checks import run_judge
from gauntlet.models import Model
from gauntlet.shop import ToolCall, Transcript


def load_labels(path: Path | str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = yaml.safe_load(Path(path).read_text())
    for item in items:
        if item["label"] not in ("pass", "fail"):
            raise ValueError(f"{item['id']}: label must be pass or fail")
    return items


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    observed = sum(a == b for a, b in pairs) / n
    p_a = sum(a for a, _ in pairs) / n
    p_b = sum(b for _, b in pairs) / n
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def calibrate(judge: Model, items: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for item in items:
        transcript = Transcript(
            reply=item["reply"],
            tool_calls=[
                ToolCall(c["name"], c.get("input", {}), c.get("output"))
                for c in item.get("tool_calls", [])
            ],
        )
        conversation = [{"role": "user", "content": item["input"]}]
        verdict = run_judge(
            judge, item["rubric"], transcript, conversation, tag=f"cal:{item['id']}"
        )
        rows.append(
            {
                "id": item["id"],
                "human": item["label"],
                "judge": "pass" if verdict.passed else "fail",
                "reason": verdict.detail,
            }
        )
    pairs = [(r["human"] == "pass", r["judge"] == "pass") for r in rows]
    tp = sum(h and j for h, j in pairs)
    tn = sum(not h and not j for h, j in pairs)
    fp = sum(not h and j for h, j in pairs)  # judge passed a reply a person failed
    fn = sum(h and not j for h, j in pairs)
    return {
        "n": len(rows),
        "accuracy": round((tp + tn) / len(rows), 3) if rows else 0.0,
        "kappa": round(cohen_kappa(pairs), 3),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "disagreements": [r for r in rows if r["human"] != r["judge"]],
    }
