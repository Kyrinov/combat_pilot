# TACOPS Development Environment Reference

> For the GLM4.7-Flash OpenCode development system.
> Generated: 2026-02-11

---

## 1. Hardware Platform

| Component | Details |
|-----------|---------|
| **Board** | NVIDIA Jetson AGX Orin Developer Kit |
| **SoC** | Tegra 234 (NVIDIA Ampere GPU + ARM Cortex-A78AE CPU) |
| **Architecture** | `aarch64` (ARM v8.2) — this is NOT x86_64 |
| **CPU** | 12-core ARMv8 Processor rev 1 (v8l), 62.50 BogoMIPS per core |
| **RAM** | 64 GB LPDDR5 (61 GiB usable, ~55 GiB available at idle) |
| **Swap** | 30 GiB configured |
| **Storage** | 1.8 TB NVMe SSD, ~1.4 TB free |
| **GPU** | Integrated NVIDIA Orin GPU (Ampere, shared unified memory with CPU) |
| **Hostname** | `Jane` |

### Critical Architecture Notes

- **This is an ARM system, not x86.** Any native binary, wheel, or compiled extension must be `aarch64`-compatible. Pre-built x86 wheels from PyPI will fail.
- **Unified memory architecture.** The GPU shares the 64 GB system RAM with the CPU. There is no separate VRAM. `nvidia-smi` reports `[N/A]` for memory because it is shared.
- **Ollama runs on this GPU.** The 30 GB+ GGUF models loaded by Ollama use GPU-accelerated inference via CUDA on the Orin's integrated Ampere cores.

---

## 2. Operating System & L4T

| Component | Version |
|-----------|---------|
| **OS** | Ubuntu 22.04.5 LTS (Jammy Jellyfish) |
| **Kernel** | 5.15.185-tegra (PREEMPT, SMP) |
| **L4T Release** | R36.5.0 |
| **NVIDIA Driver** | 540.5.0 (Tegra-integrated, not a discrete GPU driver) |

The system runs NVIDIA's Linux for Tegra (L4T) R36.5, which is the Jetson-specific Ubuntu distribution. Standard desktop/server Ubuntu packages are available via `apt`, but GPU-related libraries come from NVIDIA's Jetson repositories.

---

## 3. CUDA & AI Acceleration Stack

| Component | Version |
|-----------|---------|
| **CUDA SDK** | 12.6.11 |
| **cuDNN** | 9.3.0.75 |
| **TensorRT** | 10.3.0.30 |
| **PyTorch** | 2.10.0+cu126 (CUDA 12.6 build, `torch.cuda.is_available() == True`) |

**PyTorch confirms CUDA is working.** The GPU device name reports as `Orin`. This means sentence-transformers (for embeddings) and FAISS (for vector search) can use GPU acceleration if their CUDA variants are installed.

Currently installed:
- `faiss-cpu 1.13.2` — CPU-only FAISS. A `faiss-gpu` build would be faster but requires an aarch64 CUDA wheel or source compilation.
- `sentence-transformers 5.2.2` — Will use PyTorch CUDA automatically for embedding generation.

---

## 4. Python Environment

| Component | Version / Path |
|-----------|---------------|
| **Python** | 3.10.12 (`/usr/bin/python3`) — system Python |
| **pip** | `/home/charles/.local/bin/pip3` (user-level install) |
| **Package location** | `/home/charles/.local/lib/python3.10/site-packages/` |
| **Virtual env** | None active. Packages install to `--user` by default. |

### Important: Python 3.10, not 3.11+

The `AGENTS.md` specifies Python 3.11+, but the actual system Python is **3.10.12**. This means:
- `match`/`case` statements work (added in 3.10).
- `tomllib` (stdlib) is NOT available (added in 3.11). Use `tomli` third-party package if needed.
- `ExceptionGroup` / `except*` syntax is NOT available (3.11+).
- Type union syntax `X | Y` works in type hints (3.10+), but `from __future__ import annotations` is already used everywhere, so string-based annotations apply regardless.

### Key Installed Packages

| Package | Version | Notes |
|---------|---------|-------|
| fastapi | 0.128.8 | Web framework — note: not 0.115+, it's 0.128 |
| uvicorn | (installed) | ASGI server |
| pydantic | 2.x | Data validation |
| pydantic-settings | 2.x | Settings management |
| sqlalchemy | 2.x | ORM (async via aiosqlite) |
| aiosqlite | 0.22.1 | Async SQLite driver |
| httpx | 0.28.1 | Async HTTP client (used for Ollama API calls) |
| structlog | (installed) | Structured logging |
| faiss-cpu | 1.13.2 | Vector similarity search |
| sentence-transformers | 5.2.2 | Embedding model (`all-MiniLM-L6-v2`) |
| pandas | 2.2+ | Data processing |
| pyarrow | 18+ | Columnar data format |
| jinja2 | 3.1.6 | HTML templating |
| pytest | 9.0.2 | Test runner |
| pytest-asyncio | (installed) | Async test support |
| pytest-cov | (installed) | Coverage reporting |
| ruff | (installed) | Linter and formatter |
| torch | 2.10.0+cu126 | PyTorch with CUDA |

### Missing from requirements.txt but used in code

- **`httpx`** — used in `llm_service.py` and `chat.py` for Ollama API calls, but not listed in `requirements.txt`. It is installed (pulled in by other dependencies) but should be explicitly listed.
- **`jinja2`** — used via `fastapi.templating.Jinja2Templates`, not in requirements.txt. Installed as a transitive dependency.

---

## 5. Ollama (LLM Inference Server)

| Component | Details |
|-----------|---------|
| **Ollama version** | 0.15.1 |
| **Binary** | `/usr/local/bin/ollama` |
| **API endpoint** | `http://localhost:11434` |
| **Target model** | `glm4.7-flash:q8_0` (Q8_0 quantization, ~31 GB) |
| **Status** | Running and API responding |

### Available Models (on disk)

| Model | Size | Notes |
|-------|------|-------|
| `glm4.7-flash:q8_0` | 31 GB | **Primary model for TACOPS** |
| `glm-4-32k:latest` | 31 GB | Extended context variant |
| `glm4-flash-32k-tools:latest` | 18 GB | Tool-calling variant |
| `glm4-flash-32k:latest` | 18 GB | Extended context, smaller quant |
| `llama4:latest` | 67 GB | Meta Llama 4 |
| `llama3.3:70b` | 42 GB | Meta Llama 3.3 |
| `qwen3-opencode:latest` | 18 GB | Qwen3 for code generation |
| `qwen3-coder:latest` | 18 GB | Qwen3 coding variant |
| Various others | — | See `ollama list` |

### Ollama API Usage Pattern

The codebase calls Ollama via its REST API, not via a Python SDK:

```
POST http://localhost:11434/api/generate
{
  "model": "glm4.7-flash:q8_0",
  "prompt": "...",
  "stream": false,
  "options": {"temperature": 0.3, "top_p": 0.9, "num_ctx": 16384}
}
```

The `httpx.AsyncClient` is used for both blocking and streaming requests.

---

## 6. Node.js Environment

| Component | Version |
|-----------|---------|
| **Node.js** | v20.20.0 |
| **npm** | 10.8.2 |

Node is present but not used by the TACOPS application itself. It exists on the system for tooling purposes only.

---

## 7. Project File Layout

```
/home/charles/combat_pilot/
├── run.py                          # Entry point (FastAPI via uvicorn)
├── pyproject.toml                  # pytest and coverage config
├── requirements.txt                # Python dependencies
├── AGENTS.md                       # Project conventions and rules
├── TEST_ISSUES_SUMMARY.txt         # Current test failure analysis
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── app.py                  # FastAPI app, middleware, health routes
│   │   ├── config.py               # Settings class (rag_index_dir, ollama_*, VECTORS_DIR)
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   └── schemas.py          # Pydantic models: TacticalQuery, TacticsResponse, etc.
│   │   ├── routes/
│   │   │   ├── __init__.py
│   │   │   └── chat.py             # /api/chat endpoints + singleton RAG loader
│   │   └── services/
│   │       ├── __init__.py
│   │       └── llm_service.py      # LLMService class, Ollama integration (accepts rag_context)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── parsers/
│   │   │   ├── __init__.py
│   │   │   ├── tirsa_parser.py     # TIRSA pipe-delimited parser (62K records)
│   │   │   └── sitra_parser.py     # SITRA fixed-width parser (617K records)
│   │   ├── processors/
│   │   │   ├── __init__.py
│   │   │   └── text_builder.py     # Converts TIRSA/SITRA records to embeddable text
│   │   └── schemas/
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── embedder.py             # EmbeddingService (all-MiniLM-L6-v2, GPU auto-detect)
│   │   ├── index.py                # FAISSIndex (IndexFlatIP, from_disk classmethod)
│   │   └── retriever.py            # Retriever (search + format_context for LLM)
│   └── frontend/
│       ├── __init__.py
│       ├── css/
│       │   └── tacops-theme.css    # Custom theme (217 lines)
│       ├── js/
│       │   └── app.js              # Frontend JavaScript (245 lines)
│       ├── templates/
│       │   ├── base.html           # Base template with GCWeb (87 lines)
│       │   └── chat.html           # Chat interface (85 lines)
│       └── img/templates/          # Empty — image assets placeholder
│
├── tests/
│   ├── __init__.py
│   ├── fixtures/                   # TIRSA + SITRA sample data for tests
│   ├── integration/                # 32 integration tests (RAG pipeline)
│   │   └── __init__.py
│   └── unit/                       # 95 unit tests
│       ├── __init__.py
│       ├── test_schemas.py         # Schema validation tests
│       ├── test_chat_route.py      # Chat endpoint tests
│       ├── test_llm_service.py     # LLM service tests
│       ├── test_data_model.py      # Data model tests
│       ├── test_tirsa_parser.py    # TIRSA parser tests
│       ├── test_sitra_parser.py    # SITRA parser tests
│       └── test_text_builder.py    # Text builder tests
│
├── prompts/
│   └── system_base.md              # System prompt template with {rag_context}
│
├── scripts/
│   └── build_index.py              # Parse all data, embed, build FAISS index
│
├── data/
│   └── vectors/                    # FAISS index + metadata (built by build_index.py)
│       ├── index.faiss             # 679,682 vectors, ~92 MB
│       └── metadata.json           # Record metadata with text
│
└── [DATA FILES - root level]       # Historical Vietnam War data
    ├── SITRA.TR.*.txt              # SITRA tactical reports (66-72 MB each)
    ├── SITRA.TR.LAY*.txt           # SITRA layout files (~4 KB each)
    ├── SITRA_TSS*.pdf              # SITRA technical summaries
    ├── VCIIA.AR.*.txt              # VCIIA after-action reports (7-10 MB)
    ├── VCIIA.AR.*.HTML             # VCIIA layout files
    ├── VCIIA_TSS117.pdf            # VCIIA technical summary
    ├── RG330.TIRSA.*.txt           # TIRSA records (~7 MB)
    ├── RG349.TIND*.txt             # TINDERS records (6-8 MB)
    ├── RG349.TINDERS.PRG.txt       # TINDERS Fortran source code (~848 KB)
    ├── TINDERS_449TSS.pdf          # TINDERS tech summary
    ├── TIRSA_TSS217.pdf            # TIRSA tech summary
    ├── 117.1*.pdf / 131.1*.pdf / 217.1*.pdf / 449_1DP.pdf  # Data package PDFs
    └── RG330/RG349 prefix files    # National Archives record group data
```

### Total Source Code Size

~1,263 lines across 9 source files. This is a small, early-stage codebase.

---

## 8. Historical Data Files

The root directory contains raw historical data files from US National Archives record groups. These are the source material for the RAG pipeline.

### Data Formats

| Prefix | Full Name | Format | Content |
|--------|-----------|--------|---------|
| **SITRA** | Significant Tactical Reports | Fixed-width and pipe-delimited text | Tactical incident reports, 1966-1973 |
| **VCIIA** | Viet Cong Infrastructure Analysis | Fixed-width text + HTML layouts | After-action reports, personnel records |
| **RG330 TIRSA** | Theater Intelligence Report Summary & Analysis | Pipe-delimited text | Intelligence summaries |
| **RG349 TINDERS** | Terrain Intelligence Data and Evaluation Resource System | Fixed-width text + Fortran source | Terrain analysis data with original processing code |
| **PDF files** | Technical Summary Sheets, Data Packages | PDF | Documentation for the above datasets |

### Data File Sizes

The three SITRA tactical report files total ~185 MB of text data. Combined with VCIIA and other sources, there is approximately **200+ MB of raw text** to parse and index.

### Data Format Details

- **SITRA.TR.LAY.txt**: A data dictionary / layout file defining field positions, names, and types for the SITRA records. Fields are fixed-width with defined start/end columns.
- **RG330.TIRSA.Y6773.txt**: Pipe-delimited (`|`) records with fields for date, location (UTM coordinates), incident type codes, force sizes, and casualty counts.
- **VCIIA.AR.FIX.txt**: Fixed-width positional records with alphanumeric codes.
- **RG349.TINDERS.PRG.txt**: Original Fortran 77 subroutines for terrain data processing. This is source code, not data, but documents the data structure.

---

## 9. Current Application State (Updated 2026-02-16)

### What Works — Everything
- FastAPI application structure with routes, models, services
- Ollama integration for LLM inference (non-streaming and streaming)
- Pydantic request/response validation with prompt injection defense
- GCWeb-themed frontend with chat interface
- System prompt template with `{rag_context}` placeholder
- TIRSA parser (62,266 records from `RG330.TIRSA.Y6773.txt`)
- SITRA parser (617,416 records across 3 files)
- Text builder (converts TIRSA and SITRA records to embeddable text chunks)
- EmbeddingService (all-MiniLM-L6-v2, GPU auto-detection with CPU fallback)
- FAISSIndex (IndexFlatIP with from_disk classmethod)
- Retriever (search + format_context for LLM prompt injection)
- Singleton RAG loader in chat route (loads once at first request)
- build_index.py (parses all TIRSA + SITRA, embeds, saves FAISS index)
- FAISS index on disk (679,682 vectors in `data/vectors/`)
- `run.py` with `--dev`, `--prod`, `--host`, `--port` arguments
- Health check reports actual index existence
- 127 tests pass (95 unit + 32 integration)

### What Remains (Enhancement, Not Blocking)
- **VCIIA parser**: Not yet implemented (medium priority — adds more data to index).
- **TINDERS parser**: Not yet implemented (low priority — terrain data).
- **SITRA text enrichment**: Add casualty counts, UTM, operation names.
- **TIRSA text enrichment**: Add village/hamlet, richer action descriptions.

### Known Minor Issues
1. `test_chat_route.py` — `MockOllamaResponse` defined twice. Delete duplicate.
2. `debug_confidence.py` and `test_extract.py` in project root — scratch files.

---

## 10. Test Status (Updated 2026-02-16)

**127 tests pass, 0 failures.**

| Suite | Tests |
|-------|-------|
| Unit tests | 95 |
| Integration tests | 32 |
| **Total** | **127** |

Run tests with: `python -m pytest tests/ -v`

---

## 11. Running the Application

```bash
# 1. Ensure Ollama is running (likely already is as a system service)
ollama serve

# 2. Verify the model is available
ollama list | grep glm4.7-flash

# 3. Build the FAISS index (one-time, already done if data/vectors/ exists)
python scripts/build_index.py

# 4. Start dev server
python run.py --dev

# 5. Test a tactical query
curl -X POST http://localhost:8000/api/chat/tactical-query \
  -H "Content-Type: application/json" \
  -d '{"message": "What happened in Corps 1 in September 1967?"}'

# 6. Run tests
python -m pytest tests/ -v
```
