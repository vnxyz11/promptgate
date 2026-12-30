"""PromptGate — AI Agent Evaluation & Regression Testing Engine."""

__version__ = "1.0.0"

from promptgate.diff import compute_diff
from promptgate.parser import (
    SuiteParseError,
    discover_builtin_suites,
    get_builtin_suite,
    load_suite_file,
    parse_suite_yaml,
)
from promptgate.runner import LiveProviderConfig, run_suite, run_suite_comparison

__all__ = [
    "__version__",
    "LiveProviderConfig",
    "SuiteParseError",
    "compute_diff",
    "discover_builtin_suites",
    "get_builtin_suite",
    "load_suite_file",
    "parse_suite_yaml",
    "run_suite",
    "run_suite_comparison",
]
