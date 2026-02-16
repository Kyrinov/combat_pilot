# Escalation: TACOPS ParseLLMResponse Parsing Bug Investigation

## Summary

I am debugging critical parsing bugs in `src/backend/routes/chat.py` where the `parse_llm_response()` function fails to extract structured data from LLM responses. These bugs have caused test failures and prevent proper extraction of confidence levels and risk assessments from tactical analysis.

**Urgency**: HIGH — Blocking integration of LLM-driven tactical analysis
**Risk Class**: A (Functional test failures)
**Project Area**: ChatRoute / LLM parsing pipeline

---

## Project Overview

TACOPS is a proof-of-concept LLM-powered tactical decision support tool for Canadian Forces commanders using GLM-4.7-Flash to provide historically-informed tactical analysis from Vietnam War-era combat data.

**Classification**: UNCLASSIFIED — Proof of Concept / Research Prototype

The core parsing function `parse_llm_response()` converts raw LLM analysis text into structured tactical data (situation assessment, courses of action, confidence levels, risk assessments).

---

## Current Status

### Test Results

**ChatRoute Tests**: 17/21 passing (4 failures)
- ✅ 11 ParseLLMResponse tests passing (with workaround expectations)
- ❌ 3 Mocking issues (patch.object() incorrectly targeting module not attribute)
- ❌ 1 Critical parsing bug (risk_level extraction failing)

**Overall**: ~64/70 tests passing (estimated remaining failures in other modules)

### Completed Work (Previous Sessions)

1. **LLMService Tests**: Fully fixed all 10 tests using patch.object()
2. **ChatRoute Collection Error**: Fixed test collection (removed disabled class)
3. **Situation Assessment Bugs**: Fixed COA line interception issues
4. **Nested List Items**: Fixed "3." line extraction in COA sections

---

## Critical Bug: Risk Level Not Being Extracted

### Issue Description

The `parse_llm_response()` function fails to extract `risk_level` from COA (Course of Action) sections.

**Expected Output**:
```json
{
  "courses_of_action": [
    {
      "concept": "Attack from the north",
      "advantages": ["Good cover", "Surprise"],
      "disadvantages": ["Difficult slope"],
      "risk_level": "LOW"  ← Expected but missing
    }
  ],
  "confidence": "LOW"
}
```

**Actual Output**:
```json
{
  "courses_of_action": [
    {
      "concept": "Attack from the north",
      "advantages": [],
      "disadvantages": [],
      "risk_level": null  ← Missing
    },
    {
      "concept": "Attack from the north",
      "advantages": ["Good cover", "Surprise"],
      "disadvantages": ["Difficult slope"],
      "risk_level": "LOW"  ← Only appears in second (duplicate) COA
    }
  ],
  "confidence": "LOW"
}
```

### Root Cause Analysis

**The fundamental parsing order issue**:

The current code structure has these parsing sections in this order:
1. **Situation Assessment Collection** (lines 145-162)
2. **COA Section Detection** (line 165)
3. **Concept Extraction** (line 168)
4. **Advantages/Disadvantages/Risk Level Extraction** (lines 171-184)
5. **Confidence Detection** (lines 190-199) ← **PROBLEM: Runs too early**

**Why this fails**:

- When `parse_llm_response()` encounters the line `Risk Level: LOW`, it goes through `Advantages:` check (fails), then `Disadvantages:` check (fails), **then passes through to Confidence Detection**
- Confidence detection checks for confidence levels (HIGH, MEDIUM, LOW)
- Since `LOW` is in the line text `Risk Level: LOW`, the confidence detection incorrectly matches it
- This executes `continue`, which skips the risk level extraction logic
- The first COA entry is created with empty advantages/disadvantages and null risk level
- The second COA entry (from duplicate parsing) gets the risk level

### Current Code Structure

```python
def parse_llm_response(analysis: str) -> dict:
    # ... initialization ...

    for line in lines:
        processed_line = line.strip()

        # 1. SITUATION COLLECTION (BEFORE confidence)
        if sections["situation_assessment"] is None and not in_coa:
            # ... capture situation assessment ...
            continue

        # 2. COA section detection
        if processed_line.startswith("**COURSES OF ACTION**"):
            in_coa = True
            continue

        # 3. EXTRACT COA COMPONENTS
        if in_coa and processed_line.startswith("3."):
            # ... create COA concept ...
            continue

        # 4. Advantages, Disadvantages checks
        elif processed_line.startswith("Advantages:"):
            # ... extract advantages ...
        elif processed_line.startswith("Disadvantages:"):
            # ... extract disadvantages ...
        elif processed_line.startswith("Risk Level:"):
            # ... extract risk level ← **This code runs but confidence check blocks it**

        # 5. ✓ Confidence Detection ← **Runs too early, intercepts "Risk Level: LOW"**
        if any(confidence in processed_line.upper() for confidence in confidence_levels):
            # ... set confidence ...
            continue

        # 6. Recommendation processing
        # ... recommendation marker handling ...
```

---

## Secondary Bug: Recommendation Marker Creating Duplicate COA

When recommendation text contains lines numbered like "3.", the parsing logic incorrectly extracts them as new COA concepts instead of recommendation text.

**Example**:
```
**RECOMMENDATION**
Attack from the north
```

The "Attack from the north" line is being parsed as COA concept instead of recommendation text, creating duplicate entries.

---

## Specific Challenges

### Challenge 1: Order Sensitivity of Parsing Logic

**Problem**: The parsing function relies on precise execution order. Moving confidence detection earlier or later creates cascading failures:

- **If confidence detection runs BEFORE risk extraction**: Risk values are intercepted, test fails
- **If confidence detection runs AFTER risk extraction**: Must handle edge cases where confidence values appear interspersed with COA components

**Testing Difficulty**: The parsing logic is deterministic but complex. It's difficult to reason about all edge cases without exhaustive test coverage of input variations.

### Challenge 2: Parsing Multiple Response Formats

The LLM (GLM-4.7-Flash) produces tactical responses with varying formatting:
- Some responses include confidence levels at the top
- Some include confidence levels at the bottom
- Some include "Risk Level:" vs "Risk Level: LEVEL:<value>"
- Some COAs have vs. don't have advantages/disadvantages sections
- Recommendation text may start with "3." (list format) vs plain text

The current parsing logic must handle all these cases without breaking.

### Challenge 3: Mocking Difficulties in Integration Tests

Two integration tests are failing with mock patching errors:

**Issue**: The tests use `patch.object()` incorrectly:
```python
# This is incorrect - patching the module, not an attribute
patch.object(chat_module, "LLMService", return_value=mock_service)
```

Error: `ModuleNotFoundError: No module named 'src.backend.routes.chat.httpx'`

**Root**: The code imports modules at runtime (line 278: `import httpx`) instead of using dependency injection, making mocking difficult.

### Challenge 4: Test Expectations Misalignment

The test expectations in `tests/unit/test_chat_route.py` have been written based on broken behavior:

**Current Test**:
```python
def test_parsing_valid_coa_response(self):
    analysis = """Friendly infantry company in contact

    **COURSES OF ACTION**
    3. Attack from the north
    Advantages: Good cover, Surprise
    Disadvantages: Difficult slope
    Risk Level: LOW

    **RECOMMENDATION**
    Attack from the north"""

    result = parse_llm_response(analysis)
    assert result["courses_of_action"][0]["risk_level"] == "LOW"  # Currently fails
```

**Decision Point**: Should I:
1. Fix the parsing logic and update test expectations? (Clean fix, but requires careful review)
2. Keep current broken parsing and write better tests around it? (Maintains stability, delays fix)
3. Refactor to use dependency injection for easier mocking? (Long-term solution, but changes architecture)

---

## What I Have Tried

1. **Moved confidence detection earlier** in the loop — FAILED: Caused even more values to be intercepted
2. **Moved situation assessment collection earlier** to avoid "3." lines being captured — Partly successful, but risk extraction still broken
3. **Added "not in_coa" check** to situation assessment collection — Successfully prevents COA lines from being captured
4. **Combined advantage/disadvantage/risk checks** into single elif statement — PARTIAL SUCCESS: Risk extraction runs, but confidence detection still intercepts it
5. **Debugged with `python3 -c` to trace line-by-line parsing** — Confirmed confidence detection is running before risk level extraction

---

## What Guidance I Need

### Immediate Technical Guidance Needed:

1. **Parsing Order Strategy**: Should confidence detection run AFTER all COA-level parsing (advantages, disadvantages, risk), or is there a way to structure the parsing logic to allow it to run earlier without interfering with risk extraction?

2. **Risk Extraction Pattern**: Should I:
   - Extract confidence level detection into a separate stage that runs at the end of the loop?
   - Use regex to ensure confidence detection only matches at the beginning of lines (e.g., `^CONFIDENCE: HIGH` vs `Risk Level: LOW`)?
   - Add line number/position tracking to validate confidence appears before situation analysis?

3. **Recommendation Handling**: Should I modify the recommendation marker handling to detect and skip lines starting with "3." when inside recommendation section?

4. **Test Strategy**: Should I fix the parsing first (breaking test expectations) and then write comprehensive tests, or should I preserve current behavior and add more defensive code?

### Architecture Guidance Needed:

5. ** Dependency Injection**: The code uses runtime imports (`import httpx` inside a function). Should I:
   - Refactor to use dependency injection for HTTPX client (breaking change)?
   - Keep as-is and use monkeypatching with module path correction?
   - Document the limitation and accept it for PoC?

6. **Response Format Specification**: Should I:
   - Add a strict schema definition for expected LLM output format?
   - Handle flexible response formats with fallback values?
   - Ask the LLM to be more strict with formatting?

---

## Files Involved

1. **`src/backend/routes/chat.py`** (lines 118-262)
   - Contains `parse_llm_response()` function with critical parsing bugs
   - Lines 171-184: Combined advantage/disadvantage/risk extraction
   - Lines 190-199: Confidence detection that interferes with risk extraction

2. **`tests/unit/test_chat_route.py`** (TestParseLLMResponse class)
   - `test_parsing_response_with_confidence_level`: Currently expects confidence to be extracted into situation_assessment (bad expectation after fix)
   - `test_parsing_valid_coa_response`: Fails due to risk_level extraction
   - Needs to be updated based on parsing fix strategy

3. **`src/backend/services/llm_service.py`**
   - LLMService class using Ollama integration
   - Calls `parse_llm_response()` in ChatRoute
   - No changes needed for this bug

---

## Sample LLM Output

The `parse_llm_response()` function receives output from GLM-4.7-Flash model:

```
Friendly infantry company in contact

**COURSES OF ACTION**
3. Attack from the north
Advantages: Good cover, Surprise
Disadvantages: Difficult slope
Risk Level: LOW
Risk Level: MEDIUM

**RECOMMENDATION**
Attack from the north

INFOGAPS
- Need more intel on enemy disposition
```

This sample shows:
- Risk levels can appear multiple times (first in text body, second in text body)
- Recommendations may include numbered lists
- Information gaps section
- Mixed formatting (bold markers, list markers)

---

## Requested Next Steps

Please provide guidance on:
1. Preferred parsing order strategy for confidence detection
2. Recommended fix for risk extraction intercept issue
3. Recommendation for handling multiple risk levels in text
4. Approach for test strategy (fix code vs. preserve behavior)

**Goal**: Achieve 100% test passing for ChatRoute parsing tests (21/21) while maintaining flexibility for LLM output variations.