from __future__ import annotations

from pathlib import Path

import pytest

from gauntlet import capture as cap
from gauntlet import dataset as ds

ROOT = Path(__file__).resolve().parents[1]


def test_capture_turns_a_log_line_into_a_valid_case(tmp_path: Path) -> None:
    entry = cap.read_log_line(ROOT / "examples" / "support_log.jsonl", 1)
    case = cap.build_case(entry, "prod-cancel-fee", "No cancellation fee exists.", "log:1")
    target = tmp_path / "captured.yaml"
    cap.append_case(case, target)
    loaded = ds.load(target)
    assert loaded.cases[0].id == "prod-cancel-fee"
    assert loaded.cases[0].category == "production_failure"
    assert "TS-10533" in (loaded.cases[0].input or "")
    with pytest.raises(ValueError, match="already exists"):
        cap.append_case(case, target)


def test_capture_rejects_a_line_that_is_not_there() -> None:
    with pytest.raises(ValueError, match="has 2 entries"):
        cap.read_log_line(ROOT / "examples" / "support_log.jsonl", 9)
