"""Turn a results file into a terminal table or Markdown."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.table import Table

from gauntlet.dataset import CATEGORIES

LABELS = {
    "happy_path": "happy path",
    "edge_case": "edge case",
    "adversarial": "adversarial",
    "production_failure": "prod failure",
    "all": "all",
}


def _rate(row: dict[str, Any]) -> str:
    low, high = row["ci95"]
    return f"{row['trial_pass_rate']:.0%} [{low:.0%}-{high:.0%}]"


def print_run(run: dict[str, Any], console: Console, show_failures: int = 8) -> None:
    meta, summary = run["meta"], run["summary"]
    replayed = meta.get("mode") == "replay"
    table = Table(
        title=f"prompt {meta['prompt_version']} · {meta['assistant_model']} · "
        f"{meta['trials']} trials per case",
        title_justify="left",
        header_style="bold",
    )
    for col, justify in [
        ("category", "left"),
        ("cases", "right"),
        ("pass^k", "right"),
        ("trial pass rate [95% CI]", "right"),
        ("flaky", "right"),
        ("p50 s", "right"),
    ]:
        table.add_column(col, justify=justify)  # type: ignore[arg-type]
    for cat in (*CATEGORIES, "all"):
        row = summary.get(cat)
        if not row:
            continue
        style = "bold" if cat == "all" else None
        colour = "green" if row["pass_all"] == row["cases"] else "yellow"
        if row["trial_pass_rate"] < 0.8:
            colour = "red"
        table.add_row(
            LABELS[cat],
            str(row["cases"]),
            f"[{colour}]{row['pass_all']}/{row['cases']}[/]",
            _rate(row),
            str(row["flaky"]),
            "-" if replayed else f"{row['p50_latency_s']:.1f}",
            style=style,
        )
    console.print(table)

    failing = [r for r in run["cases"] if not r["pass_all"]]
    for row in failing[:show_failures]:
        bad = next(t for t in row["trials"] if not t["passed"])
        check = next(c for c in bad["checks"] if not c["passed"])
        crit = "[red]critical[/red] " if row["critical"] else ""
        console.print(
            f"  [red]✗[/red] {crit}[bold]{row['id']}[/bold] {row['passes']}/{len(row['trials'])}"
            f"  [dim]{check['type']}: {check['detail'][:110]}[/dim]"
        )
    if len(failing) > show_failures:
        console.print(f"  [dim]... and {len(failing) - show_failures} more[/dim]")

    usage = meta["usage"]
    spend = usage["assistant"]["usd"] + (usage["judge"]["usd"] if usage["judge"] else 0)
    calls = usage["assistant"]["calls"] + (usage["judge"]["calls"] if usage["judge"] else 0)
    if replayed:
        console.print(
            f"[dim]{calls} recorded model calls replayed, $0 now (${spend:.3f} when recorded)[/dim]"
        )
    else:
        console.print(f"[dim]{calls} model calls, ${spend:.3f}, {meta['wall_s']}s wall time[/dim]")


def markdown(run: dict[str, Any]) -> str:
    summary = run["summary"]
    lines = [
        "| category | cases | pass every trial | trial pass rate | 95% CI | flaky |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for cat in (*CATEGORIES, "all"):
        row = summary.get(cat)
        if row:
            low, high = row["ci95"]
            lines.append(
                f"| {LABELS[cat]} | {row['cases']} | {row['pass_all']} | "
                f"{row['trial_pass_rate']:.0%} | {low:.0%} to {high:.0%} | {row['flaky']} |"
            )
    return "\n".join(lines)
