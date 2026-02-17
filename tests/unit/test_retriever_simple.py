from __future__ import annotations

from pathlib import Path
from src.rag.embedder import EmbeddingService
from src.rag.index import FAISSIndex
from src.rag.retriever import Retriever


def test_retriever_integration():
    """Test end-to-end retrieval pipeline."""
    # Setup (in-memory for test)
    embedder = EmbeddingService()
    faiil_index = FAISSIndex(dimension=384)
    retriever = Retriever(index=faiil_index, embedder=embedder)

    # Test empty search
    results = retriever.search("test query", top_k=3)
    assert results == []
    print("✓ Empty search works")

    # Test context formatting
    context = retriever.format_context(results)
    assert context == "No relevant historical records found in the knowledge base."
    print("✓ Format context works")


if __name__ == "__main__":
    test_retriever_integration()
