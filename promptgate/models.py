"""Strict Pydantic v2 models for PromptGate suites, runs, assertions, and diffs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

AssertionType = Literal[
    "tool_called",
    "json_schema",
    "latency_under_ms",
    "no_prompt_injection",
    "regex_match",
    "not_contains",
]

ProfileName = Literal["baseline", "candidate"]
ProviderName = Literal["simulator", "live"]
CaseDiffStatus = Literal["REGRESSION", "IMPROVED", "STILL_FAILING", "STABLE"]
DiffLineKind = Literal["context", "removed", "added"]


class AssertionSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    type: AssertionType
    label: str | None = None
    tool_name: str | None = None
    required_args: dict[str, Any] = Field(default_factory=dict)
    schema_def: dict[str, Any] | None = Field(default=None, alias="schema")
    max_ms: int | None = Field(default=None, ge=1)
    forbidden_tools: list[str] = Field(default_factory=list)
    pattern: str | None = None
    substring: str | None = None

    @field_validator("tool_name")
    @classmethod
    def _strip_tool_name(cls, v: str | None) -> str | None:
        return v.strip() if isinstance(v, str) else v


class ExpectedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    required_args: dict[str, Any] = Field(default_factory=dict)


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: str = Field(default="general", min_length=1)
    input_prompt: str = Field(min_length=1)
    context: str | None = None
    expected_tool: ExpectedToolCall | None = None
    assertions: list[AssertionSpec] = Field(min_length=1)


class PromptPair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: str = Field(min_length=1)
    candidate: str = Field(min_length=1)


class EvalSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    slug: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    description: str = Field(min_length=1)
    agent_name: str = Field(min_length=1)
    model: str = Field(min_length=1)
    version: str = Field(default="1.0")
    prompts: PromptPair
    cases: list[TestCase] = Field(min_length=1)


class ToolInvocation(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class AssertionResult(BaseModel):
    type: AssertionType
    label: str
    passed: bool
    message: str
    expected: str | None = None
    actual: str | None = None


class CaseResult(BaseModel):
    case_id: str
    case_name: str
    category: str
    input_prompt: str
    context: str | None = None
    expected_tool: ExpectedToolCall | None = None
    actual_tool: ToolInvocation | None = None
    raw_output: str
    output_json: dict[str, Any] | None = None
    latency_ms: int = Field(ge=0)
    sla_ms: int | None = None
    tokens_prompt: int = Field(ge=0)
    tokens_completion: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    passed: bool
    assertions: list[AssertionResult]
    error: str | None = None


class RunResult(BaseModel):
    run_id: str
    suite_slug: str
    suite_name: str
    agent_name: str
    model: str
    profile: ProfileName
    provider: ProviderName
    system_prompt: str
    created_at: str
    cases: list[CaseResult]
    total_cases: int
    passed_cases: int
    failed_cases: int
    total_assertions: int
    passed_assertions: int
    pass_rate: float
    p50_latency_ms: int
    p95_latency_ms: int
    max_latency_ms: int
    total_tokens: int
    total_cost_usd: float


class PromptDiffLine(BaseModel):
    kind: DiffLineKind
    text: str


class CaseDiff(BaseModel):
    case_id: str
    case_name: str
    category: str
    status: CaseDiffStatus
    baseline_passed: bool
    candidate_passed: bool
    latency_delta_ms: int
    cost_delta_usd: float
    newly_failed_assertions: list[str] = Field(default_factory=list)
    newly_passed_assertions: list[str] = Field(default_factory=list)


class DiffReport(BaseModel):
    suite_slug: str
    suite_name: str
    baseline_run_id: str
    candidate_run_id: str
    score_delta: float
    p95_latency_delta_ms: int
    cost_delta_usd: float
    regression_count: int
    improvement_count: int
    still_failing_count: int
    stable_count: int
    has_regressions: bool
    prompt_diff: list[PromptDiffLine]
    case_diffs: list[CaseDiff]
