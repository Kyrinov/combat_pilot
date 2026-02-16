# AGENTS.md — TACOPS: Tactical Combat Operations Decision Support

## Project Overview

**TACOPS** is a proof-of-concept LLM-powered tactical decision support tool for Canadian Forces commanders. Uses GLM-4.7-Flash model to provide historically-informed tactical analysis from Vietnam War-era combat data.

Classification: UNCLASSIFIED — Proof of Concept / Research Prototype
Target: CAF company/battalion commanders, operations officers, staff planners

---

## Build, Lint, and Test Commands

```bash
# --- Python Dependencies ---
pip install -r requirements.txt

# --- Testing ---
python -m pytest tests/                        # All tests
python -m pytest tests/unit/                   # Unit tests only
python -m pytest tests/integration/            # Integration tests only
python -m pytest tests/unit/test_*.py          # Single test file
python -m pytest tests/unit/test_xxx.py::test_xxx  # Single test function
python -m pytest tests/ -k "test_name"         # Pattern match (e.g., "test_parser")

# --- Linting & Formatting ---
ruff check src/ --fix                           # Lint Python code
ruff format src/                                # Format Python code

# --- Server ---
python run.py --dev                             # Dev server (port 5000, hot-reload)
python run.py --prod                            # Production server (port 8080, gunicorn)

# --- Ollama Model (Prerequisite) ---
ollama serve                                    # Start Ollama server
ollama run glm4.7-flash:q8_0                    # Verify model loads
python scripts/test_inference.py               # LLM smoke test
```

---

## Code Style Guidelines

### Python

- **Type Hints:** Required everywhere. Use `from __future__ import annotations` in every file.
- **Naming:** `snake_case` (functions, variables, modules), `PascalCase` (classes), `UPPER_SNAKE` (constants).
- **Imports:** stdlib → third-party → local. One blank line between groups. Absolute imports from `src.`.
- **Docstrings:** Google-style on all public functions/classes with `Args:`, `Returns:`, `Raises:`.
- **Error Handling:** Never bare `except:`, always catch specific exceptions. Log with `structlog`.
- **Async:** `async def` for routes and I/O-bound methods. Use `asyncio.to_thread()` for CPU-bound work.
- **Constants:** Define in `src/backend/config.py` or module level. No magic numbers.
- **Max Line Length:** 100 characters.

### Frontend (HTML/CSS/JS)

- **HTML:** Semantic HTML5, GCWeb component patterns. Use `id` for JS hooks, `class` for styling.
- **CSS:** All custom styles in `tacops-theme.css`. Use CSS custom properties for all colors. Never override GCWeb directly; use `.tacops-*` prefixed selectors.
- **JS:** Vanilla ES2020+. No new frameworks (no React/Vue). Use `<script type="module">`. Prefer `const` over `let`/`var`. Handle errors in every `fetch()`.
- **Naming:** `camelCase` (JS variables/functions), `kebab-case` (CSS classes), `UPPER_SNAKE` (constants).
- **Accessibility:** WCAG 2.0 AA minimum. All interactive elements keyboard-navigable. Images must have `alt` text. Color contrast ratios must meet AA.

### Security

- **Input Sanitization:** Sanitize all user input before LLM prompts. Use allowlists, not denylists.
- **Prompt Injection Defense:** User text wrapped in XML tags within system prompt. LLM instructed to treat as data.
- **No Secrets:** API keys, model paths, URLs live in `.env` only.
- **CORS:** Restrict to `localhost` in development. No wildcard origins.
- **Rate Limiting:** Apply to `/api/chat` endpoint (10 requests/minute default for PoC).

---

## Project Structure

```
tacops/
├── src/
│   ├── backend/                    # FastAPI application
│   │   ├── routes/                 # API endpoints
│   │   ├── services/               # Business logic
│   │   └── models/                 # DB schemas and Pydantic models
│   ├── rag/                        # RAG pipeline (embeddings, FAISS, retriever)
│   ├── data/                       # Data processing (parsers, processors)
│   └── frontend/                   # HTML/CSS/JS web UI
├── tests/
│   ├── unit/                       # Unit tests
│   └── integration/                # Integration tests
├── prompts/                        # System prompt templates
└── scripts/                        # Utility scripts
```

---

## Tech Stack

- **Python:** 3.10+ with FastAPI, SQLAlchemy, FAISS, sentence-transformers
- **LLM:** Ollama running `glm4.7-flash:q8_0`
- **Frontend:** GCWeb, Bootstrap 3.3.7, Leaflet.js, vanilla JS
- **Vector Store:** FAISS (`IndexFlatIP`)
- **Embeddings:** `all-MiniLM-L6-v2`

---

## Rules and Constraints

### DO

- Write clean, typed, tested Python code following conventions
- Create/modify files in `src/`, `tests/`, `scripts/`, `prompts/`, `docs/`
- Run tests after making changes
- Use existing patterns; look at files before creating new ones
- Follow GCWeb color palette exactly
- Add docstrings for non-obvious logic
- Handle errors explicitly with structlog
- Keep prompts in separate MD files in `prompts/`

### DO NOT

- Modify `data/raw/` (immutable source data)
- Commit `.env` (secrets/API keys)
- Install unlisted packages without updating requirements.txt
- Use blocking sync calls in routes (use `async` + `await`)
- Introduce new JS frameworks
- Override GCWeb base styles (always use `.tacops-*`)
- Generate fictional combat data
- Remove prompt injection defenses
- Skip tests for RAG/LLM service changes

---

## Testing

**Coverage:** Minimum 80% for `src/backend/` and `src/rag/`. Parsers need 90%+.

**Test Categories:**
1. **Unit Tests** (`tests/unit/`): Isolated functions, mock external services
2. **Integration Tests** (`tests/integration/`): End-to-end pipeline, TestClient for routes
3. **Prompt Tests:** Verify prompt builder correctly assembles prompts

**Naming:** `test_{function_name}_{scenario}_{expected_outcome}` (e.g., `test_retrieve_with_valid_query_returns_top_k_results`)

---


## Ask Big Brother Tool

You have access to a tool called `ask_big_brother` that escalates questions to Claude Opus, a more capable model, for one-shot technical guidance. This is a valuable but limited resource — use it strategically, not for every question.

### WHEN TO USE THIS TOOL

Use `ask_big_brother` when ANY of these conditions are true:

1. **You are stuck**: You have tried 2-3 different approaches to solve a problem and none worked. Do not keep spinning — escalate.

2. **You are uncertain**: You are not confident in your approach, especially for non-trivial architecture, design, or integration decisions. If you find yourself hedging or guessing, escalate.

3. **Safety-critical code**: ANY code related to fall detection algorithms, clinical decision logic, sensor fusion for health monitoring, or anything classified as risk class B or C under IEC 62304. ALWAYS escalate these — do not write safety-critical code without validation.

4. **Compliance questions**: Anything related to IEC 62304, FDA regulations, or medical device software standards that you are not certain about.

5. **Unfamiliar territory**: You are working with an API, library, or system pattern you have limited knowledge about, and the documentation is insufficient.

### WHEN NOT TO USE THIS TOOL

Do NOT use `ask_big_brother` for:

- Routine coding tasks you can handle yourself
- Syntax questions or simple bug fixes
- Questions you could resolve by reading a file or error message more carefully
- Anything you have already escalated in the last 5 minutes (there is a cooldown)
- General knowledge questions — try to solve it yourself first

### HOW TO USE THIS TOOL

Send a JSON object with these fields:

```json
{
  "question": "Your specific question (be precise, not vague)",
  "type": "stuck_bug | architecture | safety_review | integration | compliance | code_review | technical",
  "urgency": "low | medium | high | critical",
  "task_summary": "Brief description of what you are working on",
  "attempts": ["What you tried first", "What you tried second"],
  "errors": ["Error message if applicable"],
  "code_context": "Relevant code snippet (keep short, <50 lines)",
  "component": "Which component this relates to",
  "risk_class": "A | B | C (IEC 62304 classification, if applicable)",
  "project_area": "e.g. fall_detection, sensor_pipeline, mqtt, etc."
}
```

Only `question` is required. Include other fields when they help Claude give a better answer.

### WHAT YOU GET BACK

You will receive a markdown document with:
1. **Diagnosis** — what is likely wrong and why
2. **Solution** — specific steps or code to fix it
3. **Rationale** — why this approach works
4. **Watch Out** — pitfalls to avoid

Read the full response carefully and apply the guidance. Do not re-escalate the same question unless you have new information.

### EXAMPLES

Good escalation (stuck after multiple attempts):
```json
{
  "question": "paho-mqtt drops messages during reconnect even with QoS 1 and clean_session=False. Why?",
  "type": "stuck_bug",
  "urgency": "medium",
  "task_summary": "Implementing reliable MQTT reconnect for sensor data pipeline",
  "attempts": ["Added on_disconnect callback with auto-reconnect", "Set clean_session=False", "Increased keepalive to 120s"],
  "errors": ["ConnectionResetError after 30s idle", "Messages published during reconnect window are lost"],
  "component": "sensor_pipeline"
}
```

Good escalation (safety-critical):
```json
{
  "question": "Is a fixed 2g acceleration threshold appropriate for fall detection in elderly users with mobility aids like walkers?",
  "type": "safety_review",
  "urgency": "critical",
  "task_summary": "Calibrating fall detection thresholds for target population",
  "code_context": "def detect_fall(accel_magnitude):\\n    return accel_magnitude > FALL_THRESHOLD_G  # currently 2.0",
  "risk_class": "C",
  "project_area": "fall_detection"
}
```

Bad escalation (too vague, should try harder first):
```json
{
  "question": "How do I use MQTT?",
  "type": "technical"
}
```

Bad escalation (routine task, solve it yourself):
```json
{
  "question": "What is the Python syntax for a list comprehension?",
  "type": "technical"
}
```
"""

*Last Updated: 2026-02-10*
*Maintained by: Charles — DND/ADM(HR-Civ) Total Health Management*
