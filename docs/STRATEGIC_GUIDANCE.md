# Strategic Guidance for GLM4.7-Flash on OpenCode

> Tactical advice for developing TACOPS effectively on this platform.
> Updated: 2026-02-16 (Opus 4.6 review)

---

## 1. Understand What You Are Building

TACOPS is a **proof-of-concept** tactical decision support tool. It is not a production military system. The goal is to demonstrate that an LLM grounded in historical Vietnam War combat data can provide useful tactical analysis to Canadian Forces commanders.

The critical pipeline is:

```
Raw Data Files → Parser → Processor → Embeddings → FAISS Index → RAG Retriever
     ✅            ✅         ✅          ✅           ✅            ✅
                                                                       ↓
Commander's Query → FastAPI → LLM Service → Ollama (GLM4.7-Flash) → Structured Response
       ✅             ✅          ✅                                      ✅
                                   ↑                                       ↓
                            RAG Context ✅                       Parse → TacticsResponse → UI
```

**Where you are now:** The entire pipeline is built and integrated. The FAISS index is building
from all 679,682 historical records (TIRSA + SITRA). Once the index build completes, the
system is ready for end-to-end testing. Your focus should now be on **quality improvements
and additional data sources**.

---

## 2. Priority Order of Work

### ~~Tier 1: Fix What's Broken~~ — DONE

All bugs fixed. 127 tests pass (95 unit + 32 integration).

### ~~Tier 2a: Data Parsers~~ — DONE

- TIRSA parser: `src/data/parsers/tirsa_parser.py` — 62,266 records parsed
- SITRA parser: `src/data/parsers/sitra_parser.py` — 617,416 records across 3 files
- Text builder: `src/data/processors/text_builder.py` — converts both formats to text chunks

### ~~Tier 2b: RAG Pipeline~~ — DONE

All three RAG modules built and integrated:
- `src/rag/embedder.py` — EmbeddingService with GPU auto-detection
- `src/rag/index.py` — FAISSIndex with `from_disk()` classmethod
- `src/rag/retriever.py` — Retriever with `format_context()` for LLM prompt
- `scripts/build_index.py` — Parses all TIRSA + SITRA data, embeds, builds FAISS index
- `src/backend/routes/chat.py` — Singleton RAG loader, retriever wired into tactical-query

### Tier 3: Quality Improvements — DO THIS NOW

1. **Enrich SITRA text chunks** — Add casualty counts (NODES/NODAM/NOCAP), UTM, operation names (OPNAM)
2. **Enrich TIRSA text chunks** — Add village/hamlet names, richer action descriptions
3. **Tune retrieval** — Test different queries, adjust top_k, evaluate relevance
4. **SITRA DATE parsing** — Parse full 6-char date (not just first 2 chars for year)

### Tier 4: Additional Data Sources

5. **VCIIA parser** — Fixed-width, layout in `VCIIA.AR.LAY.HTML`
6. **TINDERS parser** — Terrain data, reference Fortran source for field layout

### Tier 5: Polish

7. Clean up scratch files in project root
8. Fix duplicate MockOllamaResponse in test_chat_route.py
9. Add scenarios and data explorer routes (commented out in `app.py`)

---

## 3. Working Within Platform Constraints

### ARM Architecture (aarch64)

You are running on an NVIDIA Jetson AGX Orin, which is ARM-based. Keep this in mind:

- **Do not assume x86.** If you need to install any compiled package, verify it has an `aarch64` wheel or can compile from source.
- **`faiss-cpu` is installed and works.** A GPU-accelerated FAISS build would be faster for large indexes but would require building from source for aarch64 + CUDA 12.6.
- **PyTorch has CUDA support.** `sentence-transformers` will automatically use the GPU for embedding generation. This is a significant advantage for processing the 200+ MB of source data.

### Python 3.10 (not 3.11)

The system Python is 3.10.12, not 3.11+ as stated in AGENTS.md. Avoid:
- `tomllib` (use `tomli` or `toml` package instead)
- `except*` / `ExceptionGroup` syntax
- `typing.Self` (use `from __future__ import annotations` and string annotations)
- `asyncio.TaskGroup` (use `asyncio.gather` instead)

All files already use `from __future__ import annotations`, so type hint syntax is not a concern.

### Unified Memory

The Orin has 64 GB of shared memory between CPU and GPU. When loading the FAISS index and embedding models simultaneously with Ollama (which loads a 31 GB model), be conscious of total memory pressure. At idle, ~55 GB is free, but with `glm4.7-flash:q8_0` loaded, expect ~24 GB available for everything else.

### Ollama Model Loading

Ollama loads and unloads models dynamically. The first request after the model has been evicted will be slow (30-60 seconds to load 31 GB into GPU memory). Subsequent requests are fast. If you are testing, keep this in mind — timeouts need to be generous.

---

## 4. Code Patterns Already Established

Follow these patterns. Do not introduce new patterns without reason.

### Import style
```python
from __future__ import annotations

import json                           # stdlib first
from pathlib import Path
from typing import Optional

from fastapi import APIRouter          # third-party second
from pydantic import BaseModel, Field
import structlog

from src.backend.config import settings  # local third
from src.backend.models.schemas import TacticalQuery
```

### Logging
```python
logger = structlog.get_logger()
logger.info("event_name", key="value", another_key=42)
logger.error("error_event", error=str(e))
```

### Async HTTP (Ollama calls)
```python
import httpx

async with httpx.AsyncClient(timeout=60.0) as client:
    response = await client.post(url, json=payload)
    response.raise_for_status()
    result = response.json()
```

### Error handling
```python
try:
    result = await some_operation()
except SpecificError as e:
    logger.error("descriptive_event", error=str(e))
    raise HTTPException(status_code=503, detail={"error": "message"}) from e
```

### Pydantic models
```python
class MyModel(BaseModel):
    field: str = Field(..., description="Required field")
    optional_field: Optional[str] = Field(None, description="Optional")

    @field_validator("field")
    @classmethod
    def validate_field(cls, v: str) -> str:
        # validation logic
        return v
```

### Configuration
All config values go in `src/backend/config.py` via the `Settings` class. Access via `settings.attribute_name`. Do not hardcode URLs, model names, or paths elsewhere.

---

## 5. Understanding the Historical Data

The data files in the project root are from US National Archives Record Groups 330 and 349. Here is what each dataset contains and how to approach parsing:

### SITRA (Significant Tactical Reports)
- **Files**: `SITRA.TR.6668.txt` (72 MB), `SITRA.TR.69.txt` (44 MB), `SITRA.TR.7173.txt` (70 MB)
- **Layout**: `SITRA.TR.LAY.txt` — this is the data dictionary. It defines field names, types, and column positions.
- **Format**: Fixed-width positional records. Each line is one record. Fields are at defined character positions.
- **Content**: Individual tactical incidents — dates, locations (UTM coordinates), unit types, actions, casualties.
- **Approach**: Parse `SITRA.TR.LAY.txt` first to build a field mapping, then use it to parse the data files with `pandas.read_fwf()` or manual slicing.

### TIRSA (Theater Intelligence Report Summary & Analysis)
- **File**: `RG330.TIRSA.Y6773.txt` (6.6 MB)
- **Format**: Pipe-delimited (`|`) with a header row defining field names.
- **Content**: Incident-level intelligence data — date, location, province, district, means/actions/objectives codes, casualty counts.
- **Approach**: `pandas.read_csv(file, sep='|')` should work directly.

### VCIIA (Viet Cong Infrastructure and Intelligence Analysis)
- **Files**: `VCIIA.AR.FIX.txt` (8.3 MB), `VCIIA.AR.FIX.TAB.txt` (10.5 MB), `VCIIA.AR.PER1.txt` (7.2 MB), `VCIIA.AR.PER1.TAB.txt` (9.6 MB)
- **Layout**: `VCIIA.AR.LAY.HTML` — HTML-formatted data dictionary.
- **Format**: Fixed-width positional records with alphanumeric codes.
- **Content**: After-action reports, personnel intelligence.
- **Approach**: Parse the HTML layout file to extract field definitions, then parse data files positionally.

### TINDERS (Terrain Intelligence Data and Evaluation Resource System)
- **File**: `RG349.TINDERS.PRG.txt` (848 KB) — this is Fortran source code, not data.
- **Data file**: `RG349.TINDD.Y6870.txt` (6.3 MB) — terrain data.
- **Content**: Terrain characteristics — helicopter suitability, vegetation density/height, gradient, cover types.
- **Approach**: The Fortran subroutine `NOSCAN` in the PRG file documents the field structure. Use it as a reference for parsing the data file.

### PDF Files
The PDF files (117.1DP, 131.1DP, 217.1DP, 449_1DP, TSS files) are technical summary sheets and data package documentation. They describe the datasets, their provenance, and field definitions. Use them as reference when the text layout files are ambiguous.

---

## 6. RAG Pipeline Design Guidance

### Embedding Strategy

For a PoC, keep it simple:

1. Parse each dataset into records.
2. For each record, construct a natural-language text chunk that describes the incident (e.g., "On 18 Sep 1967 at grid YD986057 in I Corps, Province 02, a force of 3 elements conducted an attack using indirect fire...").
3. Embed these text chunks using `all-MiniLM-L6-v2` (384-dimensional embeddings).
4. Store in a FAISS `IndexFlatIP` (inner product, since sentence-transformers produces normalized embeddings).

### Chunking

Each parsed record from SITRA or TIRSA is naturally one chunk. For VCIIA after-action reports (which may be longer), consider chunking at logical boundaries (one record = one chunk).

### Index Size Estimate

- SITRA alone has potentially hundreds of thousands of records across 186 MB of fixed-width text.
- At 384 dimensions × 4 bytes × ~500K records = ~768 MB for the FAISS index. This fits comfortably in memory.
- Embedding 500K records with `all-MiniLM-L6-v2` on the Orin GPU should take minutes, not hours.

### Retrieval Integration

The system prompt template in `prompts/system_base.md` already has placeholders for `{rag_context}`. The integration point is clear:

```python
# In llm_service.py or a new rag_service.py:
context = retriever.search(query=situation, top_k=5)
prompt = system_prompt.format(user_input=situation, rag_context=context)
response = await ollama_call(prompt)
```

---

## 7. Testing Strategy

### All Tests Pass — Focus on Expansion

All 127 tests pass (95 unit + 32 integration). The test infrastructure is sound (pytest + pytest-asyncio with proper config in pyproject.toml).

### Mock Patterns for Ollama

Never call the real Ollama API in unit tests. Mock at the `httpx.AsyncClient` level:

```python
from unittest.mock import AsyncMock, patch

@patch("src.backend.services.llm_service.httpx.AsyncClient")
async def test_generate_analysis(mock_client_class):
    mock_response = AsyncMock()
    mock_response.json.return_value = {"response": "test analysis"}
    mock_response.raise_for_status = AsyncMock()

    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.post.return_value = mock_response
    mock_client_class.return_value = mock_client

    service = LLMService(ollama_base_url="http://test:11434")
    result = await service.generate_analysis("test situation")
    assert result["analysis"] == "test analysis"
```

### Integration Tests

When the RAG pipeline exists, write integration tests that:
1. Load a small fixture dataset (put sample records in `tests/fixtures/`)
2. Build a small FAISS index in memory
3. Query the retriever and verify relevant results come back
4. Test the full chain from HTTP request to parsed response (use FastAPI's `TestClient`)

---

## 8. Common Pitfalls to Avoid

1. **Do not modify the raw data files.** They are immutable source material. Parse them; do not edit them.

2. **Do not generate fictional combat data.** If you need test data, create clearly-labelled synthetic fixtures in `tests/fixtures/` with a note that they are fabricated for testing only.

3. **Do not introduce new frameworks.** The frontend is vanilla JS with GCWeb/Bootstrap. The backend is FastAPI. Stick with these.

4. **Do not import at module level in route files if the import is heavy.** The codebase already uses in-function imports for `httpx` (see `llm_service.py` line 52). This is intentional — it avoids loading heavy libraries at startup when they may not be needed.

5. **Do not use synchronous blocking calls in async route handlers.** Use `httpx.AsyncClient` (not `requests`), `aiosqlite` (not `sqlite3`), and `asyncio.to_thread()` for CPU-bound work like FAISS searches.

6. **Be careful with file sizes.** The SITRA files are 44-72 MB each. Do not read them entirely into memory as strings. Use streaming reads, `pandas.read_fwf()` with chunking, or line-by-line iteration.

7. **Test timeout values.** Ollama's first inference after model load takes 30-60 seconds. Set `httpx` timeouts to at least 120 seconds for LLM calls. The codebase already uses 60s for non-streaming and 120s for streaming.

8. **Watch the route prefix.** There is a known double-prefix bug. When testing endpoints, check the actual path via `/api/docs` (Swagger UI).

---

## 9. File Naming Conventions

| Location | Convention | Example |
|----------|-----------|---------|
| Python modules | `snake_case.py` | `llm_service.py` |
| Test files | `test_<module>.py` | `test_llm_service.py` |
| CSS classes | `.tacops-<name>` | `.tacops-chat-panel` |
| JS functions | `camelCase` | `submitQuery()` |
| Config constants | `UPPER_SNAKE` | `OLLAMA_BASE_URL` |
| Prompt templates | `<purpose>.md` | `system_base.md` |
| Data parsers | `<dataset>_parser.py` | `sitra_parser.py` |

---

## 10. Quick Command Reference

```bash
# Run dev server (after fixing run.py bug)
python run.py --dev

# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/unit/test_schemas.py -v

# Run tests matching a pattern
python -m pytest tests/ -k "test_valid" -v

# Lint
ruff check src/ --fix

# Format
ruff format src/

# Check Ollama
ollama list
ollama ps                    # Shows currently loaded model
curl http://localhost:11434/api/tags  # API check

# Quick LLM test
curl -s http://localhost:11434/api/generate \
  -d '{"model":"glm4.7-flash:q8_0","prompt":"Hello","stream":false}' | python3 -m json.tool

# Check CUDA
python3 -c "import torch; print(torch.cuda.is_available())"
```

---

## 11. Architecture Decisions to Respect

These decisions are already made. Do not change them without discussion:

| Decision | Rationale |
|----------|-----------|
| FastAPI over Flask/Django | Async-native, automatic OpenAPI docs, Pydantic integration |
| Ollama over direct model loading | Simpler deployment, model management, API abstraction |
| GLM4.7-Flash model | Chosen for speed/quality balance on Orin hardware |
| FAISS over Chroma/Pinecone | Local-only requirement, no external services |
| `all-MiniLM-L6-v2` embeddings | Lightweight, fast, good quality for semantic search |
| GCWeb frontend theme | Canadian government web standard (GC Web Experience Toolkit) |
| No new JS frameworks | Vanilla JS keeps the PoC simple and auditable |
| structlog over stdlib logging | Structured logging for better debugging and metrics |
| Pydantic for validation | Type safety, automatic serialization, OpenAPI schema generation |

---

## 12. What Success Looks Like

A successful PoC demonstrates:

1. A commander types a tactical situation into the chat interface.
2. The system retrieves relevant historical incidents from the Vietnam-era dataset via vector search.
3. The LLM analyzes the situation with grounding in those specific historical parallels.
4. The response follows the 5-section format (Assessment, Context, COAs, Recommendation, Gaps).
5. Citations reference actual records from the dataset, not hallucinated incidents.
6. The system explicitly labels confidence levels and marks all output as advisory.

The gap between current state and success is primarily the **data pipeline and RAG integration**. The LLM integration, API structure, and frontend already exist in functional form.
