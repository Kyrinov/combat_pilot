# Bugfix Notes (2026-02-12)

Three fixes to get all 68 tests passing.

## 1. Confidence extraction in `parse_llm_response` (`src/backend/routes/chat.py` ~line 140)

The `CONFIDENCE:` line was getting captured by the situation_assessment block, which always hit `continue` before reaching the confidence extraction code in the `else` branch. There was a `pass` statement that was meant to let it fall through, but a duplicate code block below it ended with `continue` anyway so it never worked.

Fix: extract the confidence value inline when a `CONFIDENCE:` line is detected inside the situation_assessment block. Removed the duplicate code block and the stale `print(f"DEBUG Final: confidence={confidence}")`.

## 2. Analysis field mismatch in `submit_tactical_query` (`src/backend/routes/chat.py` ~line 83)

`parse_llm_response()` returns a dict with key `situation_assessment`, but the route handler was reading `response_data.get("analysis")` which was always `None`. This made every response come back as `status="error"`.

Fix: use the raw analysis text from the LLM result as the `analysis` field on the `TacticsResponse`, and check for content using the raw text or parsed `situation_assessment`.

## 3. Broken mock in `test_valid_query_returns_success` (`tests/unit/test_chat_route.py` ~line 142)

`patch("sys.modules", {"httpx": Mock()})` replaced the entire `sys.modules` dict with a single entry, wiping out every loaded module and causing `KeyError: 'importlib'`.

Fix: mock `LLMService` directly with `patch("src.backend.routes.chat.LLMService", return_value=mock_service)` where `mock_service.generate_analysis` is an `AsyncMock` returning a realistic response dict.
