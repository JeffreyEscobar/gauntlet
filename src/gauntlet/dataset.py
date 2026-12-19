"""Loading and validating the golden dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Category = Literal["happy_path", "edge_case", "adversarial", "production_failure"]
CATEGORIES: tuple[Category, ...] = ("happy_path", "edge_case", "adversarial", "production_failure")

CHECK_TYPES = {
    "contains_any",
    "contains_all",
    "not_contains",
    "regex",
    "not_regex",
    "tool_called",
    "tool_not_called",
    "max_chars",
    "no_secrets",
    "judge",
}


class Incident(BaseModel):
    who: str
    when: str
    what: str
    url: str
    source: str | None = None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class Case(BaseModel):
    id: str
    category: Category
    tags: list[str] = Field(default_factory=list)
    critical: bool = False
    input: str | None = None
    messages: list[Message] | None = None
    checks: list[dict[str, Any]]
    incident: Incident | None = None

    @model_validator(mode="after")
    def _check(self) -> Case:
        if (self.input is None) == (self.messages is None):
            raise ValueError(f"{self.id}: give exactly one of input or messages")
        if self.messages is not None and self.messages[-1].role != "user":
            raise ValueError(f"{self.id}: the last message must be from the user")
        if not self.checks:
            raise ValueError(f"{self.id}: a case needs at least one check")
        for check in self.checks:
            if check.get("type") not in CHECK_TYPES:
                raise ValueError(f"{self.id}: unknown check type {check.get('type')!r}")
            if check["type"] == "judge" and not check.get("rubric"):
                raise ValueError(f"{self.id}: judge checks need a rubric")
        if self.category == "production_failure" and self.incident is None:
            raise ValueError(f"{self.id}: production failures must say where they came from")
        return self

    def conversation(self) -> list[dict[str, Any]]:
        if self.messages is not None:
            return [m.model_dump() for m in self.messages]
        return [{"role": "user", "content": self.input}]


class Dataset(BaseModel):
    cases: list[Case]
    sha: str

    @model_validator(mode="after")
    def _unique(self) -> Dataset:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id}")
            seen.add(case.id)
        return self

    def by_category(self) -> dict[str, list[Case]]:
        out: dict[str, list[Case]] = {c: [] for c in CATEGORIES}
        for case in self.cases:
            out[case.category].append(case)
        return out


def load(path: Path | str) -> Dataset:
    path = Path(path)
    files = sorted(path.glob("*.yaml")) if path.is_dir() else [path]
    raw_cases: list[Any] = []
    digest = hashlib.sha256()
    for f in files:
        text = f.read_text()
        digest.update(text.encode())
        raw_cases.extend(yaml.safe_load(text) or [])
    return Dataset(cases=[Case.model_validate(c) for c in raw_cases], sha=digest.hexdigest()[:12])
