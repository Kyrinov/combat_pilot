#!/usr/bin/env python3
test_line = "CONFIDENCE: MEDIUM"
confidence_levels = ["HIGH", "MEDIUM", "LOW"]

print(f"Test line: {test_line}")
print(
    f"Match CONFIDENCE: {any(conf in test_line.upper() for conf in confidence_levels)}"
)
extracted_conf = None
for conf in confidence_levels:
    if conf in test_line.upper():
        extracted_conf = conf
        break
print(f"Extracted: {extracted_conf}")
