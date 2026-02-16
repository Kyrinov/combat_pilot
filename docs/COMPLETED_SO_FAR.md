# TACOPS — What Has Been Done

> Last updated: 2026-02-16 by Opus 4.6

## Status: RAG Pipeline Complete, Index Building, 127 Tests Passing

The entire RAG pipeline is built, integrated, and tested. The FAISS index is building
from all 679,682 records (62K TIRSA + 617K SITRA). Once the index build finishes, the
system is ready for end-to-end testing.

---

## Phase 1: GLM4.7-Flash Built the RAG Components

### Created by GLM

1. **EmbeddingService** (`src/rag/embedder.py`)
   - Wraps sentence-transformers `all-MiniLM-L6-v2`
   - 384-dimensional L2-normalized embeddings
   - Batch encoding with progress bar

2. **FAISSIndex** (`src/rag/index.py`)
   - `IndexFlatIP(384)` — inner product (= cosine similarity when normalized)
   - Metadata stored in parallel list
   - Save/load to disk directory

3. **Retriever** (`src/rag/retriever.py`)
   - Combines embedder + index for semantic search
   - `format_context()` produces numbered results for LLM prompt injection

4. **LLM Service Integration** (`src/backend/services/llm_service.py`)
   - `rag_context` parameter added to `generate_analysis()`

5. **Chat Route RAG Wiring** (`src/backend/routes/chat.py`)
   - Retriever integrated into `/tactical-query` endpoint

6. **Build Index Script** (`scripts/build_index.py`)
   - Parses TIRSA data, embeds, builds FAISS index

7. **Integration Tests** (`tests/integration/`)
   - 32 integration tests covering the full RAG pipeline

---

## Phase 2: Opus 4.6 Fixes (2026-02-15 to 2026-02-16)

### Bugs Fixed

| Bug | File | What Was Wrong |
|-----|------|----------------|
| Test fixture mismatch | `tests/unit/test_tirsa_parser.py` | Tests asserted Year=67, Month=9 but fixture has Year=66, Month=6 |
| Wrong test assertion | `tests/unit/test_text_builder.py` | Test passed valid dict for SITRA expecting ValueError |
| INVERTED validation logic | `src/data/processors/text_builder.py` | TIRSA branch rejected dicts (valid), accepted non-dict/Series (invalid). SITRA branch same bug. |
| `risk_level` validation | `src/backend/models/schemas.py` | COA validation rejected `None` risk_level |
| Stray debug print | `src/data/parsers/sitra_parser.py` | `print(f"DEBUG: ...")` replaced with `logger.debug()` |
| Embedder CPU-only default | `src/rag/embedder.py` | Hardcoded `device="cpu"` instead of auto-detecting GPU |
| CUDA sm_87 incompatibility | `src/rag/embedder.py` | Orin GPU (sm_87) not in PyTorch arch list — added tensor op test fallback |
| Config path mismatch | `src/backend/config.py` | `rag_index_path` pointed to file, but FAISSIndex uses directories. Changed to `rag_index_dir` |
| Missing `from_disk()` classmethod | `src/rag/index.py` | `chat.py` called `FAISSIndex.load()` as classmethod but it was instance method |
| Per-request RAG instantiation | `src/backend/routes/chat.py` | Created new EmbeddingService + FAISSIndex on every request. Changed to singleton pattern |
| Duplicate except block | `src/backend/routes/chat.py` | Two identical `except Exception` blocks |
| SITRA not wired into build_index | `scripts/build_index.py` | SITRA parsing was stubbed out with a warning. Wired in `parse_sitra()` |
| build_index was async | `scripts/build_index.py` | Unnecessary async/await removed — script is synchronous |
| Text not in metadata | `scripts/build_index.py` | Retriever needs `meta["text"]` to display results. Added. |
| Health check hardcoded | `src/backend/app.py` | `data_indexed: False` hardcoded. Now checks for actual index file. |

### Architecture Changes

- **Singleton RAG loader**: `chat.py` now has `_get_retriever()` which loads the FAISS index
  and embedding model once at first request, then reuses for all subsequent requests.
- **`FAISSIndex.from_disk()` classmethod**: Clean way to load a saved index without
  constructing an empty instance first.
- **GPU auto-detection**: `EmbeddingService._detect_device()` tries an actual tensor
  operation on CUDA, falls back to CPU if it fails. This correctly handles Orin's sm_87
  kernel mismatch.

---

## Current State (2026-02-16)

| Component | Status | Tests |
|-----------|--------|-------|
| FastAPI backend | Done | 127 passing |
| TIRSA parser | Done | Tested |
| SITRA parser | Done | Tested against 617K records |
| Text builder | Done, fixed | Tested |
| Embedding service | Done, GPU auto-detect | Tested |
| FAISS index | Done, classmethod added | Tested |
| Retriever | Done | Tested |
| Chat route + RAG | Done, singleton | Tested |
| build_index.py | Done, SITRA wired in | Running on 679,682 chunks |
| Integration tests | 32 passing | Full pipeline coverage |
| FAISS index on disk | Building | 679,682 vectors being embedded |

### Index Build Details

- **TIRSA**: 62,266 chunks from `RG330.TIRSA.Y6773.txt`
- **SITRA 66-68**: 239,976 chunks from `SITRA.TR.6668.txt`
- **SITRA 69**: 145,249 chunks from `SITRA.TR.69.txt`
- **SITRA 71-73**: 232,191 chunks from `SITRA.TR.7173.txt`
- **Total**: 679,682 text chunks, 2,656 batches at ~1.1-1.5s/batch on CPU
- **Output**: `data/vectors/index.faiss` + `data/vectors/metadata.json`

---

## Files Modified by Opus (complete list)

| File | Change |
|------|--------|
| `src/rag/embedder.py` | GPU auto-detection via `_detect_device()` |
| `src/rag/index.py` | Added `from_disk()` classmethod |
| `src/backend/config.py` | `rag_index_path` → `rag_index_dir`, points to directory |
| `src/backend/routes/chat.py` | Singleton `_get_retriever()`, removed duplicate except, use `rag_index_dir` |
| `src/backend/app.py` | Health check reports actual index existence |
| `src/backend/models/schemas.py` | `risk_level` validation allows None |
| `src/data/processors/text_builder.py` | Fixed inverted validation in both TIRSA and SITRA branches |
| `src/data/parsers/sitra_parser.py` | Replaced debug print with logger.debug |
| `scripts/build_index.py` | Wired SITRA, made sync, text in metadata |
| `tests/unit/test_tirsa_parser.py` | Fixed assertions to match fixture (Year=66, Month=6) |
| `tests/unit/test_text_builder.py` | Fixed mixed-source test assertions |