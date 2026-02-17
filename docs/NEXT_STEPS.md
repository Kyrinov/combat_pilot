# TACOPS Next Steps — Updated 2026-02-16

## Current Status

**127 tests pass (95 unit + 32 integration).** The full RAG pipeline is built, integrated,
and tested. The FAISS index is building from all 679,682 records. Once the build finishes,
the system is ready for end-to-end testing with real queries.

### What Works Now

| Component | Status | Location |
|-----------|--------|----------|
| FastAPI app with CORS, health, info | Done | `src/backend/app.py` |
| TacticalQuery / TacticsResponse models | Done | `src/backend/models/schemas.py` |
| LLMService (Ollama async calls + RAG context) | Done | `src/backend/services/llm_service.py` |
| `/api/chat/tactical-query` endpoint + RAG | Done | `src/backend/routes/chat.py` |
| `parse_llm_response()` with COA extraction | Done | `src/backend/routes/chat.py` |
| Prompt injection detection | Done | `schemas.py:16` |
| System prompt template | Done | `prompts/system_base.md` |
| Frontend scaffold (chat UI, GCWeb theme) | Done | `src/frontend/` |
| `run.py` (dev/prod server launcher) | Done | `run.py` |
| TIRSA parser (pipe-delimited) | Done | `src/data/parsers/tirsa_parser.py` |
| SITRA parser (fixed-width + layout) | Done | `src/data/parsers/sitra_parser.py` |
| Text builder (TIRSA + SITRA to text chunks) | Done | `src/data/processors/text_builder.py` |
| EmbeddingService (GPU auto-detect) | Done | `src/rag/embedder.py` |
| FAISSIndex (with `from_disk()` classmethod) | Done | `src/rag/index.py` |
| Retriever (embedder + index + context format) | Done | `src/rag/retriever.py` |
| Singleton RAG loader in chat route | Done | `src/backend/routes/chat.py` |
| build_index.py (TIRSA + all 3 SITRA files) | Done | `scripts/build_index.py` |
| Test fixtures (TIRSA + SITRA samples) | Done | `tests/fixtures/` |
| 95 unit tests | Done | `tests/unit/` |
| 32 integration tests | Done | `tests/integration/` |
| FAISS index (679,682 vectors) | Building | `data/vectors/` |

### Verified Against Real Data

- TIRSA: 62,266 records from `RG330.TIRSA.Y6773.txt`
- SITRA 66-68: 239,976 records from `SITRA.TR.6668.txt`
- SITRA 69: 145,249 records from `SITRA.TR.69.txt`
- SITRA 71-73: 232,191 records from `SITRA.TR.7173.txt`
- **Total: 679,682 text chunks being embedded into FAISS index**

---

## RESOLVED: Chat UI Button (Fixed 2026-02-16)

The chat button had 4 bugs that were all fixed:

| Bug | Fix | By |
|-----|-----|-----|
| `<div>` instead of `<form>` for chat-form | Changed to `<form>` | GLM |
| Button permanently `disabled` | Removed `disabled` | GLM |
| `DOMContentLoaded` race condition | Removed wrapper, call setup directly | GLM |
| Unescaped `/` in regex (`/(?=</ol>)/`) killed entire JS module | Escaped as `<\/ol>` | Opus |
| Duplicate `<script>` tag | Removed | Opus |

**Lesson:** Always escape `/` inside JS regex literals as `\/`. An unescaped `/` silently
terminates the regex and causes a SyntaxError that prevents the entire module from loading.

## RESOLVED: Wrong Ollama Model Name (Fixed 2026-02-16)

Config had `glm4.7-flash:q8_0` (no hyphen) but Ollama's actual model name is
`glm-4.7-flash:q8_0` (with hyphen). Every LLM request failed with "model not found."

Fixed in `config.py` and all test files. The correct name is **`glm-4.7-flash:q8_0`**.
Always use `settings.ollama_model` rather than hardcoding the model name.

---

## SUBSEQUENT TASKS

### Tier 1: End-to-End Verification

1. **Smoke test** — Send a tactical query via the now-working UI. Verify RAG context appears
   in the response.

2. **Tune retrieval quality** — Try different queries, adjust top_k, evaluate relevance.

### Tier 2: Improve Text Quality

3. **Enrich SITRA text chunks** — The current SITRA text builder produces minimal text.
   Add casualty counts (`NODES`, `NODAM`, `NOCAP`), UTM coordinates (`UTM`), and operation
   names (`OPNAM`) for richer, more searchable embeddings. After changing the text builder,
   re-run `python scripts/build_index.py` to rebuild the index.

4. **Improve TIRSA text chunks** — Similarly, include more fields from TIRSA records in the
   natural language text (village/hamlet names, additional action/means descriptions).

### Tier 3: Additional Data Sources

5. **VCIIA parser** — `src/data/parsers/vciia_parser.py`
   - Fixed-width format, layout in `VCIIA.AR.LAY.HTML`
   - Data files: `VCIIA.AR.FIX.txt`, `VCIIA.AR.PER1.txt`
   - After-action reports and personnel intelligence
   - Wire into `build_index.py` after parser is built

6. **TINDERS parser** — `src/data/parsers/tinders_parser.py`
   - Terrain intelligence data: `RG349.TINDD.Y6870.txt`
   - Reference `RG349.TINDERS.PRG.txt` (Fortran source) for field layout
   - Helicopter suitability, vegetation, gradient data

### Tier 4: Polish

7. **Clean up scratch files** — Delete `debug_confidence.py` and `test_extract.py` from
   project root.

8. **Duplicate MockOllamaResponse** — `test_chat_route.py` has the class defined twice.
   Delete the duplicate.

9. **Empty test class** — `TestStreamChatEndpoint` in `test_chat_route.py` is empty.
   Either remove it or implement streaming tests.

10. **SITRA DATE encoding** — Values like `69010J` have a trailing type indicator. Parse
    the full 6-char date for richer temporal metadata.

---

## Known Technical Details

### CUDA on Jetson Orin (sm_87)

The PyTorch build ships with `sm_80` and `sm_90` kernels but not `sm_87` (Orin's actual
compute capability). The embedding service auto-detects this by attempting a tensor
operation on CUDA and falling back to CPU if it fails. This means:

- **Embeddings run on CPU** (slower but correct)
- **Ollama uses GPU** for LLM inference (Ollama has its own CUDA kernels)
- To get GPU embedding, you would need to build PyTorch from source with sm_87 support

### Memory Budget

| Component | Memory |
|-----------|--------|
| GLM4.7-Flash q8_0 (Ollama) | ~31 GB GPU |
| FAISS index (679K vectors) | ~1 GB RAM |
| Embedding model (all-MiniLM-L6-v2) | ~90 MB RAM |
| Python + FastAPI overhead | ~200 MB RAM |
| **Total** | ~32 GB of 64 GB |
| **Free** | ~32 GB |

### Config Values (in `src/backend/config.py`)

- `VECTORS_DIR` = `data/vectors/`
- `settings.rag_index_dir` = `data/vectors/` (directory, not file)
- `settings.ollama_base_url` = `http://localhost:11434`
- `settings.ollama_model` = `glm4.7-flash:q8_0`

---

## File Organization Reminder

Do not save working files to the project root. Use:
- `src/data/parsers/` for parser modules
- `src/data/processors/` for data processing modules
- `src/rag/` for embedding, indexing, retrieval
- `tests/unit/` for unit tests
- `tests/integration/` for integration tests
- `tests/fixtures/` for test data
- `scripts/` for utility scripts
- `data/vectors/` for persisted FAISS index files
- `docs/` for documentation
