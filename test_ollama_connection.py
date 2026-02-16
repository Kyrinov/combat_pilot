#!/usr/bin/env python3
"""Test Ollama connection from the backend environment."""

import sys
import httpx

print(f"Python version: {sys.version}")
print(f"httpx version: {httpx.__version__}")

try:
    response = httpx.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "glm-4.7-flash:q8_0",
            "prompt": "Hello test",
            "stream": False,
        },
        timeout=60.0,
    )
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Response preview: {result.get('response', '')[:100]}")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
    import traceback

    traceback.print_exc()
