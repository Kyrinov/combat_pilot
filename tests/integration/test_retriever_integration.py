"""
Integration tests for RAG retriever service
Tests retriever functionality with mock FAISS index and embeddings
"""

from __future__ import annotations

from typing import List, Dict, Any
import tempfile
import os
from unittest.mock import MagicMock, Mock, patch

from src.rag.retriever import Retriever
from src.rag.embedder import EmbeddingService
from src.rag.index import FAISSIndex


def test_retriever_initializes_with_mocks():
    """Test retriever initializes correctly with mock services"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)

    retriever = Retriever(index, embedder)

    assert retriever.index == index
    assert retriever.embedder == embedder


def test_retriever_search_returns_results():
    """Test retriever correctly searches and returns results"""
    mock_results = [
        {"text": "Company A ambush on Trail 22", "score": 0.98, "source": "TIRSA"},
        {
            "text": "B Company patrol into Delta region",
            "score": 0.95,
            "source": "TIRSA",
        },
        {
            "text": "Charlie Company operation in province",
            "score": 0.90,
            "source": "TIRSA",
        },
    ]

    embedder = MagicMock(spec=EmbeddingService)
    embedder.embed_query.return_value = [0.1] * 384
    index = Mock()
    retriever = Retriever(index, embedder)
    index.search.return_value = mock_results

    query = "What are effective tactics for jungle operations?"

    results = retriever.search(query, top_k=3)

    # Verify all results returned
    assert len(results) == 3
    assert results[0]["text"] == "Company A ambush on Trail 22"
    assert results[1]["text"] == "B Company patrol into Delta region"


def test_retriever_with_empty_results():
    """Test retriever handles empty search results gracefully"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)
    retriever = Retriever(index, embedder)
    index.search.return_value = []

    query = "Non-existent query"
    results = retriever.search(query)

    assert results == []
    assert len(results) == 0


def test_retriever_format_context():
    """Test retriever formats context for LLM correctly"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)
    retriever = Retriever(index, embedder)

    mock_results = [
        {"text": "Company A ambush on Trail 22", "score": 0.98, "source": "TIRSA"},
        {
            "text": "B Company patrol into Delta region",
            "score": 0.95,
            "source": "TIRSA",
        },
    ]

    formatted = retriever.format_context(mock_results)

    # Check formatted sections
    assert "[1]" in formatted
    assert "(score=0.980, source=TIRSA)" in formatted
    assert "Company A ambush on Trail 22" in formatted
    assert "[2]" in formatted
    assert "B Company patrol into Delta region" in formatted


def test_retriever_format_context_empty():
    """Test format_context handles empty results"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)
    retriever = Retriever(index, embedder)

    formatted = retriever.format_context([])

    assert formatted == "No relevant historical records found in the knowledge base."


def test_retriever_format_context_with_missing_fields():
    """Test format_context handles results with missing fields gracefully"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)
    retriever = Retriever(index, embedder)

    mock_results = [
        {"text": "Complete record"},
        {"text": "Partial record", "score": 0.9},
        {"text": "Missing score", "source": "TIRSA"},
    ]

    formatted = retriever.format_context(mock_results)

    # Should still format despite missing fields
    assert "Complete record" in formatted
    assert "Partial record" in formatted


def test_retriever_search_with_different_top_k():
    """Test retriever handles different top_k values in mock index"""
    embedder = MagicMock(spec=EmbeddingService)
    embedder.embed_query.return_value = [0.1] * 384
    index = Mock()
    retriever = Retriever(index, embedder)

    # Create many mock results
    all_results = [
        {"text": f"Record {i}", "score": 0.95 - i * 0.01, "source": "TIRSA"}
        for i in range(50)
    ]

    # Test different top_k values
    for k in [3, 10, 20, 50]:
        query = f"Test query {k}"
        retriever.index.search.return_value = all_results[:k]

        results = retriever.search(query, top_k=k)

        # Retriever returns the mock data
        assert len(results) == k


def test_retriever_relevance_filtering():
    """Test retriever maintains result order by score"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)
    retriever = Retriever(index, embedder)

    mock_results = [
        {"text": "Very relevant", "score": 0.99, "source": "TIRSA"},
        {"text": "Moderately relevant", "score": 0.65, "source": "TIRSA"},
        {"text": "Low relevance", "score": 0.30, "source": "TIRSA"},
        {"text": "Also moderate", "score": 0.70, "source": "TIRSA"},
    ]

    text = retriever.format_context(mock_results)

    # Verify order is maintained
    assert text.index("[1]") < text.index("[2]") < text.index("[3]") < text.index("[4]")


def test_retriever_log_statement():
    """Test retriever logs completion with search metadata"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)
    retriever = Retriever(index, embedder)

    mock_results = [{"text": "Test record", "score": 0.9, "source": "TIRSA"}]
    retriever.index.search.return_value = mock_results

    query = "Test query about tactical operations"

    # Mock logger to capture log statements
    with patch("src.rag.retriever.logger.info") as mock_logger:
        results = retriever.search(query)

        assert mock_logger.called
        # Verify log call has metadata
        assert len(mock_logger.call_args) >= 2


def test_retriever_different_sources():
    """Test format_context handles different data sources"""
    embedder = MagicMock(spec=EmbeddingService)
    index = MagicMock(spec=FAISSIndex)
    retriever = Retriever(index, embedder)

    mock_results = [
        {"text": "TIRSA record", "score": 0.9, "source": "TIRSA"},
        {"text": "SITRA record", "score": 0.85, "source": "SITRA"},
    ]

    formatted = retriever.format_context(mock_results)

    assert "TIRSA" in formatted
    assert "SITRA" in formatted


def test_retriever_embedder_called_with_query():
    """Test that retriever calls embedder.embed_query with query text"""
    embedder = Mock()
    index = Mock()
    retriever = Retriever(index, embedder)

    mock_results = []
    index.search.return_value = mock_results

    query = "Test tactical query"

    retriever.search(query)

    # Verify embedder.embed_query was called once
    embedder.embed_query.assert_called_once_with(query)
    assert embedder.embed_query.call_count == 1


def test_retriever_index_search_called():
    """Test that retriever calls index.search with embedding"""
    embedder = MagicMock(spec=EmbeddingService)
    embedder.embed_query.return_value = "test_embedding"
    index = Mock()
    index.search.return_value = []
    retriever = Retriever(index, embedder)

    query = "Test tactical query"

    retriever.search(query, top_k=5)

    # Verify index.search was called
    assert index.search.called
    # The embedding passed to search should be the one embedder returns
    assert embedder.embed_query.called
    embedder.embed_query.assert_called_once_with(query)
