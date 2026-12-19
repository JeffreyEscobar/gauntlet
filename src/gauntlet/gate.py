"""Compare two runs and decide whether the new one may ship."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gauntlet.dataset import CATEGORIES


@dataclass
class GateResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)
    deltas: dict[str, tuple[float, float]] = field(default_factory=dict)


def compare(
    baseline: dict[str, Any], current: dict[str, Any], max_drop: float = 0.05
) -> GateResult:
    """Block the release if any of these is true:

    * a critical case failed at least one trial in ``current``
    * a case that passed every trial in ``baseline`` no longer does
    * a category's trial pass rate fell by more than ``max_drop``
    """

    base = {r["id"]: r for r in baseline["cases"]}
    cur = {r["id"]: r for r in current["cases"]}
    result = GateResult(ok=True)

    for case_id, row in cur.items():
        before = base.get(case_id)
        if before is None:
            continue
        if before["pass_all"] and not row["pass_all"]:
            result.regressions.append(case_id)
        if not before["pass_all"] and row["pass_all"]:
            result.fixes.append(case_id)

    for cat in (*CATEGORIES, "all"):
        b = baseline["summary"].get(cat)
        c = current["summary"].get(cat)
        if b and c:
            result.deltas[cat] = (b["trial_pass_rate"], c["trial_pass_rate"])
            if cat != "all" and b["trial_pass_rate"] - c["trial_pass_rate"] > max_drop:
                result.reasons.append(
                    f"{cat} pass rate fell {b['trial_pass_rate']:.0%} -> {c['trial_pass_rate']:.0%}"
                )

    critical = current["summary"].get("critical_failures", [])
    if critical:
        result.reasons.append(f"critical cases failing: {', '.join(critical)}")
    if result.regressions:
        result.reasons.append(f"regressions: {', '.join(result.regressions)}")
    result.ok = not result.reasons
    return result
