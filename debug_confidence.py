#!/usr/bin/env python3
"""Debug script to test confidence extraction."""

from __future__ import annotations
import sys

sys.path.insert(0, "/home/charles/combat_pilot")

from src.backend.routes.chat import parse_llm_response

analysis = """CONFIDENCE: MEDIUM

**COURSES OF ACTION**
3. Test COA"""

result = parse_llm_response(analysis)

print(f"Result confidence: {result.get('confidence')}")
print(f"Result: {result}")

# Also test with a simple direct test
print("\n--- Direct Confidence Extraction Test ---")
test_line = "CONFIDENCE: MEDIUM"
print(f"Test line: '{test_line}'")
print(f"Starts with 'CONFIDENCE:'? {test_line.startswith('CONFIDENCE:')}")
print(f"Starts with 'CONFIDENCE '? {test_line.startswith('CONFIDENCE ')}")
confidence_levels = ["HIGH", "MEDIUM", "LOW"]
print(
    f"Case insensitive match: {any(confidence in test_line.upper() for confidence in confidence_levels)}"
)

# Test what happens with the combined condition
if (test_line.startswith("CONFIDENCE:") or test_line.startswith("CONFIDENCE ")) and (
    any(confidence in test_line.upper() for confidence in confidence_levels)
):
    print("Condition met! Should extract confidence.")
    for confidence in confidence_levels:
        if confidence in test_line.upper():
            extracted = confidence
            print(f"Extracted confidence: {extracted}")
            break
else:
    print("Condition NOT met!")
