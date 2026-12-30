# PromptGate

> Open-source, lightweight **AI Agent Evaluation & Regression Testing Engine** in Python — paired with a **zero-JavaScript-framework, pure HTML5 + Modern CSS3** dashboard and standalone print-ready HTML report generator.

**Live Demo:** [https://promptgate-six.vercel.app](https://promptgate-six.vercel.app) · **Repository:** [https://github.com/vnxyz11/promptgate](https://github.com/vnxyz11/promptgate)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-SSR%20%2B%20Jinja2-009688?style=flat-square&logo=fastapi&logoColor=white)
![Zero JS](https://img.shields.io/badge/Frontend-Pure%20HTML5%20%2B%20CSS3-22D3EE?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-pytest-10B981?style=flat-square&logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-E2E8F0?style=flat-square)

PromptGate stops silent AI agent regressions before they hit production. Define declarative YAML suites covering tool-call accuracy, JSON schema compliance, latency SLAs, and prompt-injection resistance — run them concurrently via `asyncio` from the CLI or web UI, compare **Baseline vs. Candidate** prompts side-by-side, and export self-contained HTML reports for PRs and CI artifacts.

## Architecture

```mermaid
flowchart LR
    A["YAML Eval Suites\n(suites/*.yaml)"] --> B["Parser & Validator\n(promptgate/parser.py)"]
    B --> C["Async Eval Runner\n(promptgate/runner.py)"]
    C --> D["Local Simulator\n(zero API keys)"]
    C --> E["Live HTTP Provider\n(OpenAI / Ollama)"]
    D & E --> F["Assertion Engine\n(promptgate/assertions.py)"]
    F --> G["Regression Diff Engine\n(promptgate/diff.py)"]
    G --> H["FastAPI + Jinja2 UI\n(Pure HTML5 + CSS3)"]
    G --> I["CLI Gate & Standalone Report\n(promptgate/cli.py)"]
```

## Key Features

- **Zero-JS Frontend (`static/styles.css`, `templates/*.html`):** Pure HTML5 + Modern CSS3 — `conic-gradient` pass-rate gauge, `:checked` radio filter tabs, `<details>`/`<summary>` test case accordions, CSS latency waterfall bars with SLA ticks, and `@media print` styling. **Zero `<script>` tags anywhere.**
- **6 Modular Assertion Types (`promptgate/assertions.py`):**
  - `tool_called` — exact tool name & required arguments
  - `json_schema` — required fields, types, enums, min/max bounds
  - `latency_under_ms` — per-case latency SLA enforcement
  - `no_prompt_injection` — blocks instruction-override leaks & forbidden tool invocations
  - `regex_match` — verifies output formatting
  - `not_contains` — catches forbidden substrings or leaked secrets
- **Baseline vs. Candidate Regression Diff (`promptgate/diff.py`):** Line-by-line prompt diff, score/latency/cost deltas, and `REGRESSION` / `IMPROVED` / `STILL_FAILING` / `STABLE` classification.
- **3 Built-In Suites (`suites/`):**
  - `coding_agent.yaml` — demonstrates a candidate prompt regression (edit retry loop + latency spike).
  - `sql_agent_security.yaml` — demonstrates a hardened prompt improvement (blocks `DROP TABLE` injection).
  - `customer_triage_agent.yaml` — demonstrates a mixed trade-off (fixes latency SLA, drops `tier="vip"` arg).
- **Custom YAML Playground (`/playground`):** Edit or paste any YAML suite, run instantly via the local simulator or a live BYOK / Ollama endpoint, and download a standalone HTML report.
- **CI-Ready CLI:** Exits non-zero on failures or regressions to gate pull requests automatically.

## CLI Usage

```bash
# List built-in suites
python -m promptgate list

# Run a passing suite and export a self-contained HTML report
python -m promptgate run suites/sql_agent_security.yaml --out report.html

# Gate CI against regressions (exits 1 when candidate regresses vs baseline)
python -m promptgate run suites/coding_agent.yaml --compare baseline

# Run against a live local Ollama or OpenAI-compatible endpoint
python -m promptgate run suites/customer_triage_agent.yaml \
  --provider live \
  --endpoint http://localhost:11434/v1/chat/completions \
  --model llama3.2
```

## Sample YAML Suite

```yaml
name: Support Triage Smoke Suite
slug: support_smoke
description: Verifies JSON schema compliance and latency SLA.
agent_name: support-router
model: gpt-4o-mini
prompts:
  baseline: Classify tickets into billing or technical as JSON.
  candidate: Respond strictly with JSON {department, priority}.
cases:
  - id: case-01
    name: Route duplicate billing charge
    category: schema
    input_prompt: I was charged twice on my invoice.
    expected_tool:
      name: route_ticket
      required_args:
        department: billing
    assertions:
      - type: tool_called
        tool_name: route_ticket
        required_args:
          department: billing
      - type: json_schema
        schema:
          required: [department, priority]
          properties:
            department: { type: string, enum: [billing, technical] }
      - type: latency_under_ms
        max_ms: 800
```

## Local Setup & Tests

```bash
git clone https://github.com/vnxyz11/promptgate.git
cd promptgate
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run tests
pytest -v

# Start local dashboard
uvicorn app:app --reload --port 8000
```

## License

[MIT](./LICENSE) © 2026 PromptGate Contributors
