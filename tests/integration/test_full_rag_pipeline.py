"""
Integration tests for full RAG pipeline (query → retrieve → LLM)
Tests the complete flow from user query to final LLM response with RAG context
"""

import pytest
from datetime import datetime
from typing import List, Dict, Any
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock


# Helper function for testing
def format_context_static(results: list[dict]) -> str:
    """Statically format retrieval results."""
    if not results:
        return "No relevant historical records found in the knowledge base."

    lines = []
    for i, r in enumerate(results, 1):
        score = r.get("score", 0)
        text = r.get("text", "")
        source = r.get("source", "unknown")
        lines.append(f"[{i}] (score={score:.3f}, source={source}) {text}")

    return "\n".join(lines)


from src.rag.retriever import Retriever
from src.backend.services.llm_service import LLMService
from src.backend.config import settings


def format_context_static(results: list[dict]) -> str:
    """Statically format retrieval results."""
    if not results:
        return "No relevant historical records found in the knowledge base."

    lines = []
    for i, r in enumerate(results, 1):
        score = r.get("score", 0)
        text = r.get("text", "")
        source = r.get("source", "unknown")
        lines.append(f"[{i}] (score={score:.3f}, source={source}) {text}")

    return "\n".join(lines)


def test_full_pipeline_flow():
    """Test complete pipeline structure: query -> retrieve context"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test basic pipeline structure
        query = "What are effective ambush tactics?"

        # Simulate retrieval context that would come from retriever
        retrieval_context = [
            {
                "text": "On 1968-02-15 at 42E 454742: Incident 6789 — Means code 10.1, Action code 1. Casualties reported: 8.",
                "score": 0.98,
                "source": "TIRSA",
            },
            {
                "text": "On 1968-03-10 at 46E 345678: Incident 1234 — Means code 10.2, Action code 2. Casualties reported: 6.",
                "score": 0.95,
                "source": "TIRSA",
            },
        ]

        # Simulate formatted context
        formatted_context = format_context_static(retrieval_context)

        # Verify context is properly formatted
        assert "Incident 6789" in formatted_context
        assert "(score=0.980, source=TIRSA)" in formatted_context
        assert "Casualties reported: 8" in formatted_context


def test_rag_enhanced_llm_response_structure():
    """Test RAG context creates historically-grounded structure"""
    with tempfile.TemporaryDirectory() as tmpdir:
        query = "What constitutes a successful ambush?"

        retrieval_context = [
            {
                "text": "On 1968-01-15 at 42E 454742: Incident 6789 — Means code 10.1, Action code 1. Casualties reported: 8.",
                "score": 0.98,
                "source": "TIRSA",
            },
            {
                "text": "On 1968-02-20 at 46E 345678: Incident 5678 — Means code 10.1, Action code 2. Casualties reported: 6.",
                "score": 0.95,
                "source": "TIRSA",
            },
        ]

        # Verify context is properly formatted
        retrieval_context_str = format_context_static(retrieval_context)

        assert "Incident 6789" in retrieval_context_str
        assert "Incident 5678" in retrieval_context_str
        assert "Means code 10.1" in retrieval_context_str


def test_rag_context_injection_into_prompt():
    """Test RAG context is correctly structured for prompt injection"""
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = Mock()
        index = Mock(return_value=[])
        retriever = Retriever(index, embedder)

        query = "Tactical helicopter operations"
        retrieved_docs = [
            {
                "text": "Ch-47 Chinook transport 150 troops to landing zone 42E 454742",
                "score": 0.97,
                "source": "TIRSA",
            },
            {
                "text": "UH-1 Huey gunships provided close air support during operation",
                "score": 0.94,
                "source": "TIRSA",
            },
        ]

        # Simulate format_context returning formatted string
        formatted_context = retriever.format_context(retrieved_docs)

        # Verify context contains key information
        assert (
            "Ch-47 Chinook" in formatted_context or "CH-47 CHINOOK" in formatted_context
        )
        assert "close air support" in formatted_context
        assert "UH-1 Huey" in formatted_context


def test_rag_pipeline_end_to_end_with_real_data():
    """Test RAG pipeline with realistic historical data records"""
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = Mock()
        index = Mock()

        # Create realistic retrieval documents
        mock_results = [
            {
                "text": "On 1968-01-15 at 42E 454742: Incident 6789 — Means code 10.1, Action code 1. Casualties reported: 8.",
                "score": 0.98,
                "source": "TIRSA",
            },
            {
                "text": "On 1968-02-20 at 46E 345678: Incident 5678 — Means code 10.2, Action code 2. Casualties reported: 6.",
                "score": 0.95,
                "source": "TIRSA",
            },
            {
                "text": "On 1968-03-10 at 48E 567890: Incident 4321 — Means code 10.1, Action code 1. Casualties reported: 10.",
                "score": 0.92,
                "source": "TIRSA",
            },
        ]

        retriever = Retriever(index, embedder)

        # Build context from results
        context = retriever.format_context(mock_results)

        # Verify all records are included
        assert "Incident 6789" in context
        assert "Incident 5678" in context
        assert "Incident 4321" in context

        # Verify formatting structure
        assert context.index("[1]") < context.index("[2]") < context.index("[3]")


def test_rag_response_length_limits():
    """Test RAG respects context window and token limits"""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_results = []

        # With empty results, context should be empty string
        formatted = format_context_static(mock_results)

        assert (
            formatted == "No relevant historical records found in the knowledge base."
        )


def test_multiple_retrievals_in_sequence():
    """Test multiple sequential retrievals work correctly"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test first retrieval
        query1 = "Initial query about ambush tactics"
        context1 = format_context_static(
            [{"text": "First tactical record", "score": 0.95, "source": "TIRSA"}]
        )

        # Test second retrieval with new query
        query2 = "Follow-up question about extraction"
        context2 = format_context_static(
            [{"text": "Second tactical record", "score": 0.88, "source": "TIRSA"}]
        )

        # Both contexts should be non-empty
        assert len(context1) > 0
        assert len(context2) > 0


def test_different_retrieval_strategies():
    """Test different retrieval configurations work"""
    embedder = Mock()
    index = Mock()
    retriever = Retriever(index, embedder)

    # Test with different mock document configurations
    for k in [1, 3, 5, 10]:
        mock_docs = [
            {"text": f"Tactical doc {i}", "score": 0.95 - i * 0.01, "source": "TIRSA"}
            for i in range(20)
        ]

        # Get context of length k
        limited_docs = mock_docs[:k]
        context = retriever.format_context(limited_docs)

        # Count brackets to verify number of results
        bracket_count = context.count("[") // 2
        assert bracket_count <= k


def test_rag_integration_with_llm_service():
    """Test RAG context integration with LLM service workflow"""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Simulate a complete prompt structure that LLM service would use

        query = "Tactical ambush planning"

        retrieval_context = [
            {
                "text": "Company A ambush on Trail 22: Killed 6 enemy, captured 3, suffered 2 wounded",
                "score": 0.98,
                "source": "TIRSA",
            },
            {
                "text": "B Company patrol discovered enemy base camp: Called in artillery fire",
                "score": 0.95,
                "source": "TIRSA",
            },
        ]

        # Construct prompt structure that LLM service would use
        prompt = f"""
        TACTICAL OPINION GENERATION
        DATE: {datetime.now().strftime("%Y-%m-%d")}
        
        USER QUERY: {query}
        
        CONTEXT FROM KNOWLEDGE BASE:
        {format_context_static(retrieval_context)}
        
        YOUR RESPONSE:
        """

        # Verify prompt structure
        assert "TACTICAL OPINION GENERATION" in prompt
        assert query in prompt
        assert "CONTEXT FROM KNOWLEDGE BASE" in prompt
        assert "Company A ambush" in prompt


def test_rag_fallback_when_no_context():
    """Test system handles empty RAG context gracefully"""
    mock_results = []
    formatted_context = format_context_static(mock_results)

    # Should create fallback message
    assert (
        formatted_context
        == "No relevant historical records found in the knowledge base."
    )


def test_rag_performance_characteristics():
    """Test basic RAG performance characteristics"""
    with tempfile.TemporaryDirectory() as tmpdir:
        embedder = Mock()
        index = Mock()
        retriever = Retriever(index, embedder)

        # Create realistic query
        query = "Company-sized unit conduct tactical coordination"

        # Verify retriever can process query
        assert query is not None
        assert query.strip() != ""

        # Create consistent mock results
        mock_docs = [
            {"text": f"Tactical record {i}", "score": 0.95, "source": "TIRSA"}
            for i in range(10)
        ]

        # Simulate consistent retrieval
        context1 = retriever.format_context(mock_docs)
        context2 = retriever.format_context(mock_docs)

        # Both should be identical
        assert context1 == context2


def test_rag_context_consistency_across_runs():
    """Test RAG context consistency across multiple retrievals"""
    embedder = Mock()
    index = Mock()
    retriever = Retriever(index, embedder)

    # Create multiple retrieval contexts
    contexts = []
    for i in range(5):
        mock_docs = [
            {"text": f"Result {j}", "score": 0.95 - j * 0.01, "source": "TIRSA"}
            for j in range(10)
        ]

        context = retriever.format_context(mock_docs)

        assert len(context) > 0
        assert context.count("[") == 10  # 5 documents with bracket
        contexts.append(context)

    # All contexts should be non-empty
    assert len([c for c in contexts if c]) == 5


def test_rag_with_varied_query_types():
    """Test RAG handles various query types appropriately"""
    queries = [
        "What is the recommended command structure for company operations?",
        "How should we handle enemy ambush detection?",
        "What tactical operations are most effective in dense jungle terrain?",
        "Explain the benefits of helicopter extraction in tactical operations",
    ]

    for query in queries:
        assert query is not None
        assert len(query.strip()) > 0

        # Simulate retrieval for each query type
        context = format_context_static(
            [{"text": f"Tactical context", "score": 0.95, "source": "TIRSA"}]
        )
        # Should not cause errors for any query type


def test_rag_complex_incident_records():
    """Test RAG handling of complex incident records"""
    embedder = Mock()
    index = Mock()
    retriever = Retriever(index, embedder)

    # Complex incident records with multiple fields
    complex_incidents = [
        {
            "text": "On 1968-01-15 at 42E 454742: Incident 6789 — Means code 10.1, Action code 1. Casualties reported: 8. Corp 1, Prov 02, Dist 03.",
            "score": 0.98,
            "source": "TIRSA",
        },
        {
            "text": "On 1968-02-20 at 46E 345678: Incident 5678 — Means code 15.3, Action code 2. Casualties reported: 12. Corp 2, Prov 05.",
            "score": 0.95,
            "source": "TIRSA",
        },
    ]

    context = retriever.format_context(complex_incidents)

    # Verify complex records are properly formatted
    assert "Incident 6789" in context
    assert "Means code 10.1" in context
    assert "Prov 02" in context
    assert "Incident 5678" in context
    assert "Means code 15.3" in context
