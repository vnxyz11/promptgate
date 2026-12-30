"""Regression diff engine comparing baseline and candidate evaluation runs."""

from __future__ import annotations

import difflib

from promptgate.models import (
    CaseDiff,
    CaseDiffStatus,
    DiffReport,
    PromptDiffLine,
    RunResult,
)


def compute_prompt_diff(baseline_prompt: str, candidate_prompt: str) -> list[PromptDiffLine]:
    """Build structured line-by-line diff between baseline and candidate system prompts."""
    base_lines = baseline_prompt.strip().splitlines()
    cand_lines = candidate_prompt.strip().splitlines()
    matcher = difflib.SequenceMatcher(a=base_lines, b=cand_lines)
    lines: list[PromptDiffLine] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for line in base_lines[i1:i2]:
                lines.append(PromptDiffLine(kind="context", text=line))
        elif tag == "delete":
            for line in base_lines[i1:i2]:
                lines.append(PromptDiffLine(kind="removed", text=line))
        elif tag == "insert":
            for line in cand_lines[j1:j2]:
                lines.append(PromptDiffLine(kind="added", text=line))
        elif tag == "replace":
            for line in base_lines[i1:i2]:
                lines.append(PromptDiffLine(kind="removed", text=line))
            for line in cand_lines[j1:j2]:
                lines.append(PromptDiffLine(kind="added", text=line))

    return lines


def compute_diff(baseline: RunResult, candidate: RunResult) -> DiffReport:
    """Compare a baseline run against a candidate run and flag regressions/improvements."""
    base_by_id = {c.case_id: c for c in baseline.cases}
    cand_by_id = {c.case_id: c for c in candidate.cases}

    ordered_ids: list[str] = []
    for c in candidate.cases:
        if c.case_id not in ordered_ids:
            ordered_ids.append(c.case_id)
    for c in baseline.cases:
        if c.case_id not in ordered_ids:
            ordered_ids.append(c.case_id)

    case_diffs: list[CaseDiff] = []
    regression_count = 0
    improvement_count = 0
    still_failing_count = 0
    stable_count = 0

    for cid in ordered_ids:
        b = base_by_id.get(cid)
        c = cand_by_id.get(cid)
        if b is None or c is None:
            continue

        if b.passed and not c.passed:
            status: CaseDiffStatus = "REGRESSION"
            regression_count += 1
        elif not b.passed and c.passed:
            status = "IMPROVED"
            improvement_count += 1
        elif not b.passed and not c.passed:
            status = "STILL_FAILING"
            still_failing_count += 1
        else:
            status = "STABLE"
            stable_count += 1

        base_asserts = {a.label: a.passed for a in b.assertions}
        cand_asserts = {a.label: a.passed for a in c.assertions}

        newly_failed = [
            label
            for label, passed in cand_asserts.items()
            if not passed and base_asserts.get(label, True)
        ]
        newly_passed = [
            label
            for label, passed in cand_asserts.items()
            if passed and not base_asserts.get(label, True)
        ]

        case_diffs.append(
            CaseDiff(
                case_id=cid,
                case_name=c.case_name,
                category=c.category,
                status=status,
                baseline_passed=b.passed,
                candidate_passed=c.passed,
                latency_delta_ms=c.latency_ms - b.latency_ms,
                cost_delta_usd=round(c.cost_usd - b.cost_usd, 6),
                newly_failed_assertions=newly_failed,
                newly_passed_assertions=newly_passed,
            )
        )

    return DiffReport(
        suite_slug=candidate.suite_slug,
        suite_name=candidate.suite_name,
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        score_delta=round(candidate.pass_rate - baseline.pass_rate, 1),
        p95_latency_delta_ms=candidate.p95_latency_ms - baseline.p95_latency_ms,
        cost_delta_usd=round(candidate.total_cost_usd - baseline.total_cost_usd, 6),
        regression_count=regression_count,
        improvement_count=improvement_count,
        still_failing_count=still_failing_count,
        stable_count=stable_count,
        has_regressions=regression_count > 0,
        prompt_diff=compute_prompt_diff(baseline.system_prompt, candidate.system_prompt),
        case_diffs=case_diffs,
    )
