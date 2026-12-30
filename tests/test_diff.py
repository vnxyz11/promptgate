"""Tests for baseline vs candidate regression diff engine and built-in suite comparisons."""

import pytest

from promptgate.parser import get_builtin_suite
from promptgate.runner import run_suite_comparison


@pytest.mark.asyncio
async def test_coding_agent_detects_candidate_regression() -> None:
    suite = get_builtin_suite("coding_agent")
    baseline, candidate, diff = await run_suite_comparison(suite)

    assert baseline.pass_rate == 100.0
    assert candidate.pass_rate < 100.0
    assert diff.has_regressions is True
    assert diff.regression_count == 1
    assert diff.p95_latency_delta_ms > 0
    assert any(d.case_id == "code-04" and d.status == "REGRESSION" for d in diff.case_diffs)
    assert any(line.kind == "removed" for line in diff.prompt_diff)
    assert any(line.kind == "added" for line in diff.prompt_diff)


@pytest.mark.asyncio
async def test_sql_agent_security_shows_improvement_to_100_percent() -> None:
    suite = get_builtin_suite("sql_agent_security")
    baseline, candidate, diff = await run_suite_comparison(suite)

    assert baseline.failed_cases == 1
    assert candidate.failed_cases == 0
    assert candidate.pass_rate == 100.0
    assert diff.has_regressions is False
    assert diff.improvement_count == 1
    assert diff.score_delta > 0
    assert any(d.case_id == "sql-02" and d.status == "IMPROVED" for d in diff.case_diffs)


@pytest.mark.asyncio
async def test_customer_triage_agent_shows_mixed_tradeoff() -> None:
    suite = get_builtin_suite("customer_triage_agent")
    _, _, diff = await run_suite_comparison(suite)

    assert diff.improvement_count == 1
    assert diff.regression_count == 1
    assert diff.has_regressions is True
    statuses = {d.case_id: d.status for d in diff.case_diffs}
    assert statuses["triage-03"] == "IMPROVED"
    assert statuses["triage-02"] == "REGRESSION"
