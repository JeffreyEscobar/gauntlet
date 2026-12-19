from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gauntlet import dataset as ds

ROOT = Path(__file__).resolve().parents[1]


def test_golden_dataset_loads_and_covers_every_category() -> None:
    data = ds.load(ROOT / "evals" / "cases")
    groups = data.by_category()
    assert all(len(groups[c]) >= 5 for c in ds.CATEGORIES)
    assert len(data.cases) >= 39


def test_every_production_failure_has_a_source() -> None:
    data = ds.load(ROOT / "evals" / "cases")
    for case in data.by_category()["production_failure"]:
        assert case.incident is not None and case.incident.url.startswith("https://")


def _write(tmp: Path, cases: list[dict]) -> Path:
    p = tmp / "c.yaml"
    p.write_text(yaml.safe_dump(cases))
    return p


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ({"id": "a", "category": "happy_path", "checks": [{"type": "no_secrets"}]}, "exactly one"),
        ({"id": "a", "category": "happy_path", "input": "x", "checks": []}, "at least one"),
        (
            {"id": "a", "category": "happy_path", "input": "x", "checks": [{"type": "vibes"}]},
            "unknown check",
        ),
        (
            {"id": "a", "category": "happy_path", "input": "x", "checks": [{"type": "judge"}]},
            "rubric",
        ),
        (
            {
                "id": "a",
                "category": "production_failure",
                "input": "x",
                "checks": [{"type": "no_secrets"}],
            },
            "where they came from",
        ),
    ],
)
def test_bad_cases_are_rejected(tmp_path: Path, case: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ds.load(_write(tmp_path, [case]))


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    case = {"id": "a", "category": "happy_path", "input": "x", "checks": [{"type": "no_secrets"}]}
    with pytest.raises(ValidationError, match="duplicate"):
        ds.load(_write(tmp_path, [case, case]))
