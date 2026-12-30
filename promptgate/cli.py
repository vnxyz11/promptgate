"""Command-line interface for PromptGate CI gating and HTML report generation."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Sequence

from promptgate.diff import compute_diff
from promptgate.parser import SuiteParseError, discover_builtin_suites, load_suite_file
from promptgate.reporter import render_standalone_html
from promptgate.runner import LiveProviderConfig, run_suite


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promptgate",
        description="PromptGate — AI Agent Evaluation & Regression Testing Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List built-in YAML evaluation suites")

    run_cmd = sub.add_parser("run", help="Run a YAML evaluation suite")
    run_cmd.add_argument("suite", help="Path to YAML evaluation suite file")
    run_cmd.add_argument(
        "--profile",
        choices=["candidate", "baseline"],
        default="candidate",
        help="Prompt profile to evaluate (default: candidate)",
    )
    run_cmd.add_argument(
        "--compare",
        choices=["baseline", "none"],
        default="baseline",
        help="Compare candidate against baseline prompt (default: baseline)",
    )
    run_cmd.add_argument(
        "--provider",
        choices=["simulator", "live"],
        default="simulator",
        help="Execution provider (default: simulator)",
    )
    run_cmd.add_argument("--endpoint", default="", help="OpenAI-compatible endpoint URL")
    run_cmd.add_argument("--model", default="llama3.2", help="Model name for live provider")
    run_cmd.add_argument("--api-key", default="", help="Optional Bearer API key for live provider")
    run_cmd.add_argument("--out", default="", help="Output path for self-contained HTML report")
    run_cmd.add_argument(
        "--no-fail-on-regression",
        action="store_true",
        help="Always exit 0 even when assertions fail or regressions occur",
    )
    return parser


def _print_summary(run_result, diff_report) -> None:
    print(f"\nPromptGate Eval — {run_result.suite_name} [{run_result.profile}]")
    print(f"  Agent / Model : {run_result.agent_name} / {run_result.model}")
    print(
        f"  Assertions    : {run_result.passed_assertions}/{run_result.total_assertions} "
        f"({run_result.pass_rate:.1f}%)"
    )
    print(
        f"  Latency P50/95: {run_result.p50_latency_ms}ms / {run_result.p95_latency_ms}ms"
    )
    print(f"  Est. Cost     : ${run_result.total_cost_usd:.5f}")
    if diff_report is not None:
        print(
            f"  Diff vs Base  : score {diff_report.score_delta:+.1f}% | "
            f"{diff_report.regression_count} regression(s) | "
            f"{diff_report.improvement_count} improvement(s)"
        )
    print("\n  Cases:")
    diff_map = {d.case_id: d.status for d in diff_report.case_diffs} if diff_report else {}
    for case in run_result.cases:
        badge = "PASS" if case.passed else "FAIL"
        diff_tag = f" [{diff_map[case.case_id]}]" if case.case_id in diff_map else ""
        print(
            f"    [{badge}] {case.case_id:<12} {case.latency_ms:>5}ms  "
            f"{case.case_name}{diff_tag}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "list":
        suites = discover_builtin_suites()
        for suite in suites:
            print(f"{suite.slug:<24} {len(suite.cases)} cases  — {suite.name}")
        return 0

    if args.command == "run":
        suite_path = Path(args.suite)
        try:
            suite = load_suite_file(suite_path)
        except FileNotFoundError as exc:
            print(f"Error: {exc}")
            return 2
        except SuiteParseError as exc:
            print("Suite validation failed:")
            for err in exc.errors:
                print(f"  - {err}")
            return 2

        live_cfg = None
        if args.provider == "live":
            if not args.endpoint.strip():
                print("Error: --endpoint is required when --provider live")
                return 2
            live_cfg = LiveProviderConfig(
                endpoint=args.endpoint,
                model=args.model,
                api_key=args.api_key,
            )

        async def _execute():
            candidate = await run_suite(
                suite,
                profile=args.profile,
                provider=args.provider,
                live_config=live_cfg,
            )
            baseline = None
            diff = None
            if args.compare == "baseline" and args.profile == "candidate":
                baseline = await run_suite(
                    suite,
                    profile="baseline",
                    provider=args.provider,
                    live_config=live_cfg,
                )
                diff = compute_diff(baseline, candidate)
            return baseline, candidate, diff

        baseline, candidate, diff = asyncio.run(_execute())
        _print_summary(candidate, diff)

        if args.out:
            out_path = Path(args.out)
            html = render_standalone_html(candidate, baseline=baseline, diff=diff)
            out_path.write_text(html, encoding="utf-8")
            print(f"\n  Saved standalone HTML report -> {out_path} ({len(html):,} bytes)")

        failed = candidate.failed_cases > 0 or (diff is not None and diff.has_regressions)
        if failed and not args.no_fail_on_regression:
            print("\nGate status: BLOCKED (failures or regressions detected)")
            return 1
        print("\nGate status: PASSED")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
