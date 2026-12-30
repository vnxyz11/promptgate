"""Tests for FastAPI routes (zero-JS HTML assertions) and CLI exit codes."""

from pathlib import Path

from fastapi.testclient import TestClient

from promptgate.cli import main as cli_main
from promptgate.parser import get_builtin_suite_raw
from promptgate.web import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["suites"] == 3


def test_static_css_served() -> None:
    resp = client.get("/static/styles.css")
    assert resp.status_code == 200
    assert "conic-gradient" in resp.text


def test_dashboard_zero_js_and_all_suites() -> None:
    for slug in ("coding_agent", "sql_agent_security", "customer_triage_agent"):
        resp = client.get(f"/?suite={slug}")
        assert resp.status_code == 200
        html = resp.text
        assert "<script" not in html.lower()
        assert "conic-gradient" not in html  # lives in CSS file
        assert "class=\"gauge\"" in html
        assert "<details" in html
        assert f"/export/{slug}--candidate" in html


def test_run_suite_post_endpoint() -> None:
    resp = client.post(
        "/run",
        data={"suite_slug": "sql_agent_security", "provider": "simulator"},
    )
    assert resp.status_code == 200
    assert "<script" not in resp.text.lower()
    assert "SQL Agent Security Suite" in resp.text
    assert "100.0%" in resp.text


def test_playground_get_and_valid_post() -> None:
    get_resp = client.get("/playground?preset=customer_triage_agent")
    assert get_resp.status_code == 200
    assert "<script" not in get_resp.text.lower()
    assert "customer_triage_agent" in get_resp.text

    raw_yaml = get_builtin_suite_raw("sql_agent_security")
    post_resp = client.post(
        "/playground/run",
        data={"raw_yaml": raw_yaml, "provider": "simulator", "profile": "candidate"},
    )
    assert post_resp.status_code == 200
    assert "<script" not in post_resp.text.lower()
    assert "Evaluation Results" in post_resp.text
    assert "Download Standalone HTML Report" in post_resp.text


def test_playground_invalid_yaml_preserves_input_and_returns_400() -> None:
    bad_yaml = "name: broken\nslug: BAD SLUG\ncases: []"
    resp = client.post(
        "/playground/run",
        data={"raw_yaml": bad_yaml, "provider": "simulator", "profile": "candidate"},
    )
    assert resp.status_code == 400
    assert 'role="alert"' in resp.text
    assert "YAML validation failed" in resp.text
    assert "name: broken" in resp.text


def test_export_builtin_and_custom_standalone_reports() -> None:
    resp = client.get("/export/coding_agent--candidate")
    assert resp.status_code == 200
    assert "attachment" in resp.headers.get("content-disposition", "")
    assert "<script" not in resp.text.lower()
    assert "<style>" in resp.text
    assert "conic-gradient" in resp.text  # CSS inlined for zero-dependency report

    raw_yaml = get_builtin_suite_raw("sql_agent_security")
    custom = client.post("/export/custom", data={"raw_yaml": raw_yaml, "profile": "candidate"})
    assert custom.status_code == 200
    assert "<style>" in custom.text
    assert "<script" not in custom.text.lower()


def test_cli_list_and_run_exit_codes(tmp_path: Path) -> None:
    assert cli_main(["list"]) == 0

    out_html = tmp_path / "sql_report.html"
    rc_pass = cli_main(["run", "suites/sql_agent_security.yaml", "--out", str(out_html)])
    assert rc_pass == 0
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "<style>" in content
    assert "<script" not in content.lower()

    rc_fail = cli_main(["run", "suites/coding_agent.yaml", "--compare", "baseline"])
    assert rc_fail == 1

    rc_override = cli_main(
        ["run", "suites/coding_agent.yaml", "--compare", "baseline", "--no-fail-on-regression"]
    )
    assert rc_override == 0
