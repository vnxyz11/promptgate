"""Self-contained zero-JS HTML report renderer with embedded CSS."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from promptgate.models import DiffReport, RunResult

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT_DIR / "templates"
STYLES_PATH = ROOT_DIR / "static" / "styles.css"


def _build_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )


def render_standalone_html(
    candidate: RunResult,
    baseline: RunResult | None = None,
    diff: DiffReport | None = None,
) -> str:
    """Render a self-contained, print-ready HTML report with embedded CSS."""
    env = _build_env()
    template = env.get_template("report_standalone.html")
    embedded_css = STYLES_PATH.read_text(encoding="utf-8") if STYLES_PATH.exists() else ""
    diff_by_id = {d.case_id: d for d in diff.case_diffs} if diff else {}
    return template.render(
        run=candidate,
        baseline=baseline,
        diff=diff,
        diff_by_id=diff_by_id,
        embedded_css=embedded_css,
    )
