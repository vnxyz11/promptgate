"""Tests for YAML suite parsing and Pydantic schema validation."""

import pytest

from promptgate.parser import SuiteParseError, discover_builtin_suites, get_builtin_suite, parse_suite_yaml


def test_builtin_suites_all_load_and_validate() -> None:
    suites = discover_builtin_suites()
    slugs = [s.slug for s in suites]
    assert slugs == ["coding_agent", "customer_triage_agent", "sql_agent_security"]
    for suite in suites:
        assert len(suite.cases) == 5
        assert suite.prompts.baseline.strip()
        assert suite.prompts.candidate.strip()


def test_get_builtin_suite_unknown_raises_keyerror() -> None:
    with pytest.raises(KeyError):
        get_builtin_suite("nonexistent_suite")


def test_parse_valid_minimal_yaml() -> None:
    raw = """
name: Mini Suite
slug: mini_suite
description: Small test suite.
agent_name: mini-agent
model: gpt-4o-mini
prompts:
  baseline: Base prompt
  candidate: Candidate prompt
cases:
  - id: c1
    name: Simple test
    input_prompt: Hello
    assertions:
      - type: regex_match
        pattern: "ok"
"""
    suite = parse_suite_yaml(raw)
    assert suite.slug == "mini_suite"
    assert len(suite.cases) == 1
    assert suite.cases[0].assertions[0].type == "regex_match"


def test_parse_empty_yaml_raises_error() -> None:
    with pytest.raises(SuiteParseError) as exc:
        parse_suite_yaml("   \n  ")
    assert any("empty" in err.lower() for err in exc.value.errors)


def test_parse_malformed_yaml_includes_line_number() -> None:
    bad = "name: broken\n  slug: [unclosed\n"
    with pytest.raises(SuiteParseError) as exc:
        parse_suite_yaml(bad)
    assert any("line" in err.lower() for err in exc.value.errors)


def test_parse_missing_fields_and_invalid_assertion_type() -> None:
    bad = """
name: Bad Suite
slug: bad_suite
description: Missing agent and bad assertion.
prompts:
  baseline: Base
  candidate: Cand
cases:
  - id: c1
    name: Case 1
    input_prompt: Test
    assertions:
      - type: unknown_assertion
"""
    with pytest.raises(SuiteParseError) as exc:
        parse_suite_yaml(bad)
    joined = " | ".join(exc.value.errors)
    assert "agent_name" in joined
    assert "model" in joined
    assert "assertions.0.type" in joined
