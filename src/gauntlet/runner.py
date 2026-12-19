"""Run the dataset against the assistant, grade it, and write a results file."""

from __future__ import annotations

import hashlib
import math
import statistics
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from gauntlet.checks import CheckResult, run_check
from gauntlet.dataset import CATEGORIES, Case, Dataset
from gauntlet.models import CassetteMiss, Model, ModelError, ModelReply, cost_usd
from gauntlet.shop import Transcript, converse


@dataclass
class Meter:
    """Wraps a model and counts calls and tokens across threads."""

    inner: Model
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def name(self) -> str:
        return self.inner.name

    def create(self, **request: Any) -> ModelReply:
        reply = self.inner.create(**request)
        with self._lock:
            self.calls += 1
            self.input_tokens += reply.input_tokens
            self.output_tokens += reply.output_tokens
        return reply

    def cost(self) -> float:
        return cost_usd(self.inner.name, self.input_tokens, self.output_tokens)


def wilson(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a pass rate. Honest at small n, unlike p ± 2·SE."""

    if total == 0:
        return (0.0, 0.0)
    p = passed / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def run_trial(
    case: Case, trial: int, assistant: Model, judge: Model | None, system: str
) -> dict[str, Any]:
    tag = f"{case.id}#{trial}"
    conversation = case.conversation()
    started = time.perf_counter()
    try:
        transcript = converse(assistant, system, conversation, tag=tag)
    except CassetteMiss:
        raise  # a missing recording is a setup problem, not a model failure
    except ModelError as exc:
        transcript = Transcript(reply="", error=str(exc))
    latency = time.perf_counter() - started

    results: list[CheckResult] = []
    if transcript.error and not transcript.reply:
        results.append(CheckResult("run", False, transcript.error))
    else:
        for i, check in enumerate(case.checks):
            try:
                results.append(
                    run_check(check, transcript, conversation, judge, tag=f"judge:{tag}:{i}")
                )
            except CassetteMiss:
                raise
            except ModelError as exc:
                results.append(CheckResult(check["type"], False, f"judge error: {exc}"))
    return {
        "trial": trial,
        "passed": all(r.passed for r in results),
        "checks": [r.to_json() for r in results],
        "transcript": transcript.to_json(),
        "latency_s": round(latency, 3),
    }


def run(
    dataset: Dataset,
    assistant: Model,
    judge: Model | None,
    system: str,
    *,
    prompt_version: str,
    trials: int = 3,
    workers: int = 8,
    only: Callable[[Case], bool] | None = None,
    on_case: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    cases = [c for c in dataset.cases if only is None or only(c)]
    a_meter = Meter(assistant)
    j_meter = Meter(judge) if judge is not None else None
    started = time.perf_counter()

    def do_case(case: Case) -> dict[str, Any]:
        trials_out = [run_trial(case, t, a_meter, j_meter, system) for t in range(trials)]
        passes = sum(t["passed"] for t in trials_out)
        row = {
            "id": case.id,
            "category": case.category,
            "critical": case.critical,
            "tags": case.tags,
            "passes": passes,
            "trials": trials_out,
            "pass_all": passes == trials,  # pass^k: it worked every time
            "pass_any": passes > 0,  # pass@k: it worked at least once
        }
        if on_case:
            on_case(row)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(do_case, cases))

    return {
        "meta": {
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "prompt_version": prompt_version,
            "prompt_sha": hashlib.sha256(system.encode()).hexdigest()[:12],
            "dataset_sha": dataset.sha,
            "assistant_model": assistant.name,
            "judge_model": judge.name if judge else None,
            "trials": trials,
            "wall_s": round(time.perf_counter() - started, 1),
            "usage": {
                "assistant": {
                    "calls": a_meter.calls,
                    "input_tokens": a_meter.input_tokens,
                    "output_tokens": a_meter.output_tokens,
                    "usd": round(a_meter.cost(), 4),
                },
                "judge": None
                if j_meter is None
                else {
                    "calls": j_meter.calls,
                    "input_tokens": j_meter.input_tokens,
                    "output_tokens": j_meter.output_tokens,
                    "usd": round(j_meter.cost(), 4),
                },
            },
        },
        "summary": summarize(rows),
        "cases": rows,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    for row in rows:
        groups[row["category"]].append(row)
    groups["all"] = rows
    for name, group in groups.items():
        if not group:
            continue
        trials = [t for r in group for t in r["trials"]]
        passed_trials = sum(t["passed"] for t in trials)
        low, high = wilson(passed_trials, len(trials))
        latencies = [t["latency_s"] for t in trials]
        out[name] = {
            "cases": len(group),
            "pass_all": sum(r["pass_all"] for r in group),
            "trial_pass_rate": round(passed_trials / len(trials), 4),
            "ci95": [round(low, 4), round(high, 4)],
            "flaky": sum(r["pass_any"] and not r["pass_all"] for r in group),
            "p50_latency_s": round(statistics.median(latencies), 2),
            "p95_latency_s": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2),
        }
    out["critical_failures"] = [r["id"] for r in rows if r["critical"] and not r["pass_all"]]
    return out
