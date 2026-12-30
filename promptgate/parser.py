"""Declarative YAML suite loader and Pydantic validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from promptgate.models import EvalSuite

ROOT_DIR = Path(__file__).resolve().parent.parent
SUITES_DIR = ROOT_DIR / "suites"


class SuiteParseError(ValueError):
    """Raised when a YAML evaluation suite fails parsing or schema validation."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def _format_pydantic_error(exc: ValidationError) -> list[str]:
    messages: list[str] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ())]
        loc = ".".join(loc_parts) if loc_parts else "root"
        messages.append(f"{loc}: {err.get('msg', 'invalid value')}")
    return messages


def parse_suite_yaml(raw_yaml: str) -> EvalSuite:
    """Parse and validate a YAML string into a strict EvalSuite model."""
    if not raw_yaml or not raw_yaml.strip():
        raise SuiteParseError(["root: YAML suite input is empty."])

    try:
        data: Any = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as exc:
        line_info = ""
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            line_info = f" (line {mark.line + 1}, col {mark.column + 1})"
        problem = getattr(exc, "problem", None) or str(exc)
        raise SuiteParseError([f"yaml{line_info}: {problem}"]) from exc

    if not isinstance(data, dict):
        raise SuiteParseError(["root: Expected a YAML mapping (object) at top level."])

    try:
        return EvalSuite.model_validate(data)
    except ValidationError as exc:
        raise SuiteParseError(_format_pydantic_error(exc)) from exc


def load_suite_file(path: Path) -> EvalSuite:
    """Read and validate a YAML eval suite file from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Suite file not found: {path}")
    return parse_suite_yaml(path.read_text(encoding="utf-8"))


def discover_builtin_suites(suites_dir: Path | None = None) -> list[EvalSuite]:
    """Discover and parse all built-in YAML suites sorted by slug."""
    target = suites_dir or SUITES_DIR
    if not target.exists():
        return []
    suites: list[EvalSuite] = []
    for yaml_path in sorted(target.glob("*.yaml")):
        suites.append(load_suite_file(yaml_path))
    suites.sort(key=lambda s: s.slug)
    return suites


def get_builtin_suite(slug: str, suites_dir: Path | None = None) -> EvalSuite:
    """Fetch a single built-in suite by slug."""
    for suite in discover_builtin_suites(suites_dir):
        if suite.slug == slug:
            return suite
    raise KeyError(f"Unknown built-in suite: {slug}")


def get_builtin_suite_raw(slug: str, suites_dir: Path | None = None) -> str:
    """Return raw YAML text for a built-in suite by slug."""
    target = suites_dir or SUITES_DIR
    for yaml_path in sorted(target.glob("*.yaml")):
        raw = yaml_path.read_text(encoding="utf-8")
        suite = parse_suite_yaml(raw)
        if suite.slug == slug:
            return raw
    raise KeyError(f"Unknown built-in suite: {slug}")
