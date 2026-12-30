"""FastAPI web application serving PromptGate's zero-JS HTML5 + CSS3 dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from promptgate.models import DiffReport, EvalSuite, ProfileName, ProviderName, RunResult
from promptgate.parser import (
    SuiteParseError,
    discover_builtin_suites,
    get_builtin_suite,
    get_builtin_suite_raw,
    parse_suite_yaml,
)
from promptgate.reporter import render_standalone_html
from promptgate.runner import LiveProviderConfig, run_suite_comparison

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = ROOT_DIR / "templates"
STATIC_DIR = ROOT_DIR / "static"

app = FastAPI(
    title="PromptGate",
    description="Open-source AI Agent Evaluation & Regression Testing Engine (Zero-JS HTML5 + CSS3).",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Best-effort in-memory cache for recent runs (Vercel cold starts fall back cleanly to deterministic recompute)
_RUN_CACHE: dict[str, tuple[RunResult, RunResult, DiffReport]] = {}


def _cache_comparison(baseline: RunResult, candidate: RunResult, diff: DiffReport) -> None:
    _RUN_CACHE[candidate.run_id] = (baseline, candidate, diff)
    _RUN_CACHE[baseline.run_id] = (baseline, candidate, diff)
    # Keep memory bounded
    if len(_RUN_CACHE) > 60:
        oldest_key = next(iter(_RUN_CACHE))
        _RUN_CACHE.pop(oldest_key, None)


def _build_dashboard_context(
    request: Request,
    *,
    suites: list[EvalSuite],
    active_suite: EvalSuite,
    baseline: RunResult,
    candidate: RunResult,
    diff: DiffReport,
    provider: ProviderName = "simulator",
    notice: str | None = None,
) -> dict[str, Any]:
    diff_by_id = {d.case_id: d for d in diff.case_diffs}
    return {
        "request": request,
        "active_nav": "dashboard",
        "suites": suites,
        "active_suite": active_suite,
        "baseline": baseline,
        "run": candidate,
        "diff": diff,
        "diff_by_id": diff_by_id,
        "provider": provider,
        "notice": notice,
        "export_url": f"/export/{candidate.run_id}",
    }


@app.get("/health", response_class=JSONResponse)
async def health() -> JSONResponse:
    suites = discover_builtin_suites()
    return JSONResponse({"status": "ok", "suites": len(suites), "engine": "promptgate"})


@app.get("/", response_class=HTMLResponse)
async def dashboard(
    request: Request,
    suite: str = Query(default="coding_agent"),
) -> HTMLResponse:
    suites = discover_builtin_suites()
    if not suites:
        raise HTTPException(status_code=500, detail="No built-in YAML suites found.")

    try:
        active_suite = get_builtin_suite(suite)
    except KeyError:
        active_suite = suites[0]

    baseline, candidate, diff = await run_suite_comparison(active_suite, provider="simulator")
    _cache_comparison(baseline, candidate, diff)

    ctx = _build_dashboard_context(
        request,
        suites=suites,
        active_suite=active_suite,
        baseline=baseline,
        candidate=candidate,
        diff=diff,
        provider="simulator",
    )
    return templates.TemplateResponse(request, "dashboard.html", ctx)


@app.post("/run", response_class=HTMLResponse)
async def run_builtin_suite(
    request: Request,
    suite_slug: str = Form(...),
    provider: str = Form("simulator"),
    endpoint: str = Form(""),
    model: str = Form("llama3.2"),
    api_key: str = Form(""),
) -> HTMLResponse:
    suites = discover_builtin_suites()
    try:
        active_suite = get_builtin_suite(suite_slug)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Suite '{suite_slug}' not found.") from exc

    resolved_provider: ProviderName = "live" if provider == "live" else "simulator"
    live_cfg: LiveProviderConfig | None = None
    notice: str | None = None

    if resolved_provider == "live":
        if not endpoint.strip():
            resolved_provider = "simulator"
            notice = "Endpoint URL was empty — ran with Deterministic Local Simulator instead."
        else:
            live_cfg = LiveProviderConfig(
                endpoint=endpoint.strip(),
                model=model.strip() or active_suite.model,
                api_key=api_key.strip(),
            )

    baseline, candidate, diff = await run_suite_comparison(
        active_suite,
        provider=resolved_provider,
        live_config=live_cfg,
    )
    _cache_comparison(baseline, candidate, diff)

    ctx = _build_dashboard_context(
        request,
        suites=suites,
        active_suite=active_suite,
        baseline=baseline,
        candidate=candidate,
        diff=diff,
        provider=resolved_provider,
        notice=notice,
    )
    return templates.TemplateResponse(request, "dashboard.html", ctx)


@app.get("/playground", response_class=HTMLResponse)
async def playground(
    request: Request,
    preset: str = Query(default="sql_agent_security"),
) -> HTMLResponse:
    suites = discover_builtin_suites()
    try:
        raw_yaml = get_builtin_suite_raw(preset)
        active_preset = preset
    except KeyError:
        active_preset = suites[0].slug if suites else ""
        raw_yaml = get_builtin_suite_raw(active_preset) if active_preset else ""

    return templates.TemplateResponse(
        request,
        "playground.html",
        {
            "request": request,
            "active_nav": "playground",
            "suites": suites,
            "active_preset": active_preset,
            "raw_yaml": raw_yaml,
            "provider": "simulator",
            "profile": "candidate",
            "endpoint": "http://localhost:11434/v1/chat/completions",
            "model": "llama3.2",
            "errors": [],
            "run": None,
            "baseline": None,
            "diff": None,
            "diff_by_id": {},
            "export_url": None,
        },
    )


@app.post("/playground/run", response_class=HTMLResponse)
async def playground_run(
    request: Request,
    raw_yaml: str = Form(""),
    provider: str = Form("simulator"),
    profile: str = Form("candidate"),
    endpoint: str = Form(""),
    model: str = Form("llama3.2"),
    api_key: str = Form(""),
) -> HTMLResponse:
    suites = discover_builtin_suites()
    resolved_provider: ProviderName = "live" if provider == "live" else "simulator"
    resolved_profile: ProfileName = "baseline" if profile == "baseline" else "candidate"
    errors: list[str] = []

    try:
        suite = parse_suite_yaml(raw_yaml)
    except SuiteParseError as exc:
        errors = exc.errors
        return templates.TemplateResponse(
            request,
            "playground.html",
            {
                "request": request,
                "active_nav": "playground",
                "suites": suites,
                "active_preset": "",
                "raw_yaml": raw_yaml,
                "provider": resolved_provider,
                "profile": resolved_profile,
                "endpoint": endpoint,
                "model": model,
                "errors": errors,
                "run": None,
                "baseline": None,
                "diff": None,
                "diff_by_id": {},
                "export_url": None,
            },
            status_code=400,
        )

    live_cfg: LiveProviderConfig | None = None
    if resolved_provider == "live":
        if not endpoint.strip():
            errors = ["endpoint: Provide an OpenAI-compatible or local Ollama URL for live mode."]
            return templates.TemplateResponse(
                request,
                "playground.html",
                {
                    "request": request,
                    "active_nav": "playground",
                    "suites": suites,
                    "active_preset": "",
                    "raw_yaml": raw_yaml,
                    "provider": resolved_provider,
                    "profile": resolved_profile,
                    "endpoint": endpoint,
                    "model": model,
                    "errors": errors,
                    "run": None,
                    "baseline": None,
                    "diff": None,
                    "diff_by_id": {},
                    "export_url": None,
                },
                status_code=400,
            )
        live_cfg = LiveProviderConfig(
            endpoint=endpoint.strip(),
            model=model.strip() or suite.model,
            api_key=api_key.strip(),
        )

    baseline, candidate, diff = await run_suite_comparison(
        suite,
        provider=resolved_provider,
        live_config=live_cfg,
    )
    active_run = baseline if resolved_profile == "baseline" else candidate
    _cache_comparison(baseline, candidate, diff)
    diff_by_id = {d.case_id: d for d in diff.case_diffs}

    return templates.TemplateResponse(
        request,
        "playground.html",
        {
            "request": request,
            "active_nav": "playground",
            "suites": suites,
            "active_preset": suite.slug,
            "raw_yaml": raw_yaml,
            "provider": resolved_provider,
            "profile": resolved_profile,
            "endpoint": endpoint or "http://localhost:11434/v1/chat/completions",
            "model": model or suite.model,
            "errors": [],
            "run": active_run,
            "baseline": baseline,
            "diff": diff,
            "diff_by_id": diff_by_id,
            "export_url": f"/export/{active_run.run_id}",
        },
    )


@app.get("/export/{run_id}")
async def export_report(run_id: str) -> Response:
    cached = _RUN_CACHE.get(run_id)
    if cached is not None:
        baseline, candidate, diff = cached
        target_run = baseline if run_id.endswith("--baseline") else candidate
        html = render_standalone_html(target_run, baseline=baseline, diff=diff)
        filename = f"promptgate-{run_id}.html"
        return Response(
            content=html,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # Stateless fallback for Vercel serverless cold starts: "<slug>--candidate" or "<slug>--baseline"
    if "--" in run_id:
        slug, profile_part = run_id.split("--", 1)
        if profile_part in ("candidate", "baseline"):
            try:
                suite = get_builtin_suite(slug)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.") from exc
            baseline, candidate, diff = await run_suite_comparison(suite, provider="simulator")
            target_run = baseline if profile_part == "baseline" else candidate
            html = render_standalone_html(target_run, baseline=baseline, diff=diff)
            filename = f"promptgate-{run_id}.html"
            return Response(
                content=html,
                media_type="text/html; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )

    raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")


@app.post("/export/custom")
async def export_custom_report(
    raw_yaml: str = Form(...),
    profile: str = Form("candidate"),
) -> Response:
    try:
        suite = parse_suite_yaml(raw_yaml)
    except SuiteParseError as exc:
        raise HTTPException(status_code=400, detail="; ".join(exc.errors)) from exc

    baseline, candidate, diff = await run_suite_comparison(suite, provider="simulator")
    target_run = baseline if profile == "baseline" else candidate
    html = render_standalone_html(target_run, baseline=baseline, diff=diff)
    filename = f"promptgate-{suite.slug}-{profile}.html"
    return Response(
        content=html,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
