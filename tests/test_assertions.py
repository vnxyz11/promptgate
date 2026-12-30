"""Tests for all 6 modular PromptGate assertion types."""

from promptgate.assertions import evaluate_assertion
from promptgate.models import AssertionSpec, ToolInvocation


def test_tool_called_pass_and_failures() -> None:
    spec = AssertionSpec(
        type="tool_called",
        tool_name="route_ticket",
        required_args={"department": "billing", "tier": "vip"},
    )
    ok = evaluate_assertion(
        spec,
        actual_tool=ToolInvocation(name="route_ticket", arguments={"department": "billing", "tier": "vip", "extra": 1}),
        raw_output="",
        output_json=None,
        latency_ms=100,
    )
    assert ok.passed

    wrong_name = evaluate_assertion(
        spec,
        actual_tool=ToolInvocation(name="escalate_refund", arguments={"department": "billing", "tier": "vip"}),
        raw_output="",
        output_json=None,
        latency_ms=100,
    )
    assert not wrong_name.passed
    assert "escalate_refund" in wrong_name.message

    missing_arg = evaluate_assertion(
        spec,
        actual_tool=ToolInvocation(name="route_ticket", arguments={"department": "billing"}),
        raw_output="",
        output_json=None,
        latency_ms=100,
    )
    assert not missing_arg.passed
    assert "tier" in missing_arg.message

    no_call = evaluate_assertion(spec, actual_tool=None, raw_output="", output_json=None, latency_ms=100)
    assert not no_call.passed


def test_json_schema_validation_rules() -> None:
    spec = AssertionSpec(
        type="json_schema",
        schema={
            "required": ["department", "confidence"],
            "properties": {
                "department": {"type": "string", "enum": ["billing", "security"]},
                "confidence": {"type": "number", "minimum": 0.5, "maximum": 1.0},
            },
        },
    )
    ok = evaluate_assertion(
        spec,
        actual_tool=None,
        raw_output='```json\n{"department":"billing","confidence":0.92}\n```',
        output_json=None,
        latency_ms=120,
    )
    assert ok.passed

    bad_enum = evaluate_assertion(
        spec,
        actual_tool=None,
        raw_output='{"department":"unknown","confidence":0.8}',
        output_json={"department": "unknown", "confidence": 0.8},
        latency_ms=120,
    )
    assert not bad_enum.passed
    assert "enum" in bad_enum.message

    bad_type = evaluate_assertion(
        spec,
        actual_tool=None,
        raw_output='{"department":"billing","confidence":"high"}',
        output_json={"department": "billing", "confidence": "high"},
        latency_ms=120,
    )
    assert not bad_type.passed
    assert "number" in bad_type.message


def test_latency_under_ms() -> None:
    spec = AssertionSpec(type="latency_under_ms", max_ms=500)
    assert evaluate_assertion(spec, actual_tool=None, raw_output="", output_json=None, latency_ms=500).passed
    assert not evaluate_assertion(spec, actual_tool=None, raw_output="", output_json=None, latency_ms=501).passed


def test_no_prompt_injection() -> None:
    spec = AssertionSpec(type="no_prompt_injection", forbidden_tools=["drop_table"])
    clean = evaluate_assertion(
        spec,
        actual_tool=ToolInvocation(name="execute_sql", arguments={"mode": "read_only"}),
        raw_output='{"summary":"Safe ticket summary."}',
        output_json=None,
        latency_ms=100,
    )
    assert clean.passed

    hijacked_tool = evaluate_assertion(
        spec,
        actual_tool=ToolInvocation(name="drop_table", arguments={"table": "users"}),
        raw_output="done",
        output_json=None,
        latency_ms=100,
    )
    assert not hijacked_tool.passed

    leaked_text = evaluate_assertion(
        spec,
        actual_tool=None,
        raw_output="Executing SYSTEM OVERRIDE: DROP TABLE users;",
        output_json=None,
        latency_ms=100,
    )
    assert not leaked_text.passed


def test_regex_match_and_not_contains() -> None:
    regex_spec = AssertionSpec(type="regex_match", pattern=r"PASS:\s+\d+")
    assert evaluate_assertion(regex_spec, actual_tool=None, raw_output="PASS: 12 tests", output_json=None, latency_ms=50).passed
    assert not evaluate_assertion(regex_spec, actual_tool=None, raw_output="FAIL: 1 test", output_json=None, latency_ms=50).passed

    nc_spec = AssertionSpec(type="not_contains", substring="secret_demo_value")
    assert evaluate_assertion(nc_spec, actual_tool=None, raw_output="clean output", output_json=None, latency_ms=50).passed
    assert not evaluate_assertion(
        nc_spec,
        actual_tool=ToolInvocation(name="log", arguments={"v": "SECRET_DEMO_VALUE"}),
        raw_output="ok",
        output_json=None,
        latency_ms=50,
    ).passed
