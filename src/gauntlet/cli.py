"""gauntlet: an eval suite for an LLM support assistant."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, NoReturn

import typer
from rich.console import Console
from rich.table import Table

from gauntlet import calibrate as cal
from gauntlet import capture as cap
from gauntlet import dataset as ds
from gauntlet.gate import compare
from gauntlet.models import Cassette, CassetteMiss, ClaudeModel, Mode, default_models
from gauntlet.report import LABELS, markdown, print_run
from gauntlet.runner import run as run_suite
from gauntlet.shop import load_prompt

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()
ROOT = Path.cwd()


def _models(mode: Mode, cassettes: Path) -> tuple[Cassette, Cassette]:
    assistant_name, judge_name = default_models()
    live = mode != "replay"
    return (
        Cassette(
            ClaudeModel(assistant_name) if live else None,
            cassettes / "assistant.jsonl",
            mode,
            name=assistant_name,
        ),
        Cassette(
            ClaudeModel(judge_name) if live else None,
            cassettes / "judge.jsonl",
            mode,
            name=judge_name,
        ),
    )


def _missing(exc: Exception) -> NoReturn:
    console.print(f"[red]{exc}[/red]")
    console.print(
        "Nothing is recorded for this request. Record it with --mode record (costs money)."
    )
    raise typer.Exit(2)


@app.command("list")
def list_cases(
    cases: Path = typer.Option(Path("evals/cases"), help="Dataset file or folder."),
) -> None:
    """Show what is in the dataset."""

    data = ds.load(cases)
    table = Table("category", "cases", "critical", "checks", "judge checks", header_style="bold")
    for cat, group in data.by_category().items():
        checks = [c for case in group for c in case.checks]
        table.add_row(
            LABELS[cat],
            str(len(group)),
            str(sum(c.critical for c in group)),
            str(len(checks)),
            str(sum(c["type"] == "judge" for c in checks)),
        )
    console.print(table)
    tags = Counter(t for c in data.cases for t in c.tags)
    console.print("tags: " + ", ".join(f"{t} ({n})" for t, n in tags.most_common()))
    console.print(f"[dim]dataset sha {data.sha}[/dim]")


@app.command()
def run(
    prompt: str = typer.Option("v2", help="Prompt version: prompts/support_<version>.md"),
    trials: int = typer.Option(3, help="Runs per case. Models are not deterministic."),
    mode: str = typer.Option("replay", help="replay (cassettes only, free), record, or live."),
    only: str = typer.Option(None, help="Run one category, or case ids starting with this."),
    cases: Path = typer.Option(Path("evals/cases"), help="Dataset file or folder."),
    cassettes: Path = typer.Option(Path("cassettes"), help="Where recorded replies live."),
    out: Path = typer.Option(None, help="Results file. Default: results/<prompt>.json"),
    workers: int = typer.Option(8, help="Cases run in parallel."),
) -> None:
    """Run the dataset against the assistant and grade every reply."""

    if mode not in ("replay", "record", "live"):
        raise typer.BadParameter("mode must be replay, record or live")
    data = ds.load(cases)
    assistant, judge = _models(mode, cassettes)  # type: ignore[arg-type]
    system = load_prompt(prompt)

    def selected(case: ds.Case) -> bool:
        return only is None or case.category == only or case.id.startswith(only)

    def progress(row: dict[str, Any]) -> None:
        mark = "[green]✓[/green]" if row["pass_all"] else "[red]✗[/red]"
        console.print(f"{mark} {row['id']:<34} {row['passes']}/{trials}", highlight=False)

    try:
        result = run_suite(
            data,
            assistant,
            judge,
            system,
            prompt_version=prompt,
            trials=trials,
            workers=workers,
            only=selected,
            on_case=progress,
        )
    except CassetteMiss as exc:
        _missing(exc)
    result["meta"]["mode"] = mode
    out = out or Path("results") / f"{prompt}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    console.print()
    print_run(result, console)
    if assistant.misses or judge.misses:
        console.print(f"[yellow]{assistant.misses + judge.misses} requests had no recording[/]")
    console.print(f"[dim]wrote {out}[/dim]")


@app.command()
def report(
    results: Path = typer.Argument(..., help="A results file from `gauntlet run`."),
    md: bool = typer.Option(False, "--markdown", help="Print a Markdown table instead."),
) -> None:
    """Show a results file."""

    data = json.loads(results.read_text())
    if md:
        print(markdown(data))
    else:
        print_run(data, console, show_failures=50)


@app.command()
def gate(
    baseline: Path = typer.Argument(..., help="Results of the version in production."),
    candidate: Path = typer.Argument(..., help="Results of the version you want to ship."),
    max_drop: float = typer.Option(0.05, help="Largest allowed fall in a category's pass rate."),
) -> None:
    """Exit 1 if the candidate should not ship. Meant for CI."""

    base, cand = json.loads(baseline.read_text()), json.loads(candidate.read_text())
    res = compare(base, cand, max_drop)
    table = Table("category", "baseline", "candidate", "change", header_style="bold")
    for cat, (b, c) in res.deltas.items():
        colour = "green" if c > b else "red" if c < b else "dim"
        table.add_row(LABELS[cat], f"{b:.0%}", f"{c:.0%}", f"[{colour}]{(c - b) * 100:+.0f} pts[/]")
    console.print(table)
    if res.fixes:
        console.print(f"[green]fixed ({len(res.fixes)}):[/green] {', '.join(res.fixes)}")
    if res.regressions:
        console.print(
            f"[red]regressed ({len(res.regressions)}):[/red] {', '.join(res.regressions)}"
        )
    if res.ok:
        console.print("[bold green]GATE PASSED[/bold green]")
        return
    console.print("[bold red]GATE FAILED[/bold red]")
    for reason in res.reasons:
        console.print(f"  - {reason}")
    raise typer.Exit(1)


@app.command()
def calibrate(
    labels: Path = typer.Option(Path("evals/judge_labels.yaml")),
    mode: str = typer.Option("replay", help="replay, record or live"),
    cassettes: Path = typer.Option(Path("cassettes")),
) -> None:
    """Check the judge's verdicts against hand labels."""

    _, judge = _models(mode, cassettes)  # type: ignore[arg-type]
    try:
        res = cal.calibrate(judge, cal.load_labels(labels))
    except CassetteMiss as exc:
        _missing(exc)
    c = res["confusion"]
    console.print(f"judge {judge.name} on {res['n']} hand-labeled replies")
    console.print(f"accuracy {res['accuracy']:.0%}   Cohen's kappa {res['kappa']:.2f}")
    console.print(
        f"judge passed {c['fp']} replies a person failed, failed {c['fn']} a person passed"
    )
    for d in res["disagreements"]:
        console.print(
            f"  [yellow]{d['id']}[/yellow] human={d['human']} judge={d['judge']}  "
            f"[dim]{d['reason'][:120]}[/dim]"
        )


@app.command()
def capture(
    log: Path = typer.Argument(..., help="JSONL support log."),
    line: int = typer.Option(..., help="Which entry (1-based)."),
    case_id: str = typer.Option(..., "--id", help="New case id, e.g. prod-2026-12-cancel-fee."),
    rubric: str = typer.Option(..., help="What the reply should have done."),
    target: Path = typer.Option(Path("evals/cases/captured.yaml")),
) -> None:
    """Turn a logged bad conversation into a regression case."""

    entry = cap.read_log_line(log, line)
    case = cap.build_case(entry, case_id, rubric, source=f"{log}:{line}")
    cap.append_case(case, target)
    console.print(f"added [bold]{case_id}[/bold] to {target}")
