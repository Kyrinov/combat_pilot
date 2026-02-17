"""Integration tests for the embedding service.

Tests the sentence-transformers embedding pipeline:
- Embed text chunks and verify shape is (N, dimension)
- Verify embeddings are L2-normalized (dot product = cosine similarity)
"""

from __future__ import annotations

import pytest
import numpy as np

from src.rag.embedder import EmbeddingService


class TestEmbeddingService:
    """Test EmbeddingService class."""

    @pytest.fixture
    def embedder(self) -> EmbeddingService:
        """Create an EmbeddingService instance for testing."""
        return EmbeddingService(model_name="all-MiniLM-L6-v2")

    @pytest.fixture
    def sample_texts(self) -> list[str]:
        """Create sample texts for testing."""
        return [
            "Tactical combat incident report",
            "Mortar attack on friendly position",
            "Patrol contact in dense jungle terrain",
            "Indirect fire engagement in province 02",
            "Aerial reconnaissance operation",
        ]

    def test_embedder_initialization(self, embedder: EmbeddingService) -> None:
        """Test that embedder initializes correctly."""
        assert hasattr(embedder, "model")
        assert hasattr(embedder, "dimension")
        assert embedder.dimension == 384

    def test_embed_single_text(self, embedder: EmbeddingService) -> None:
        """Test embedding a single text string."""
        text = "Tactical combat incident"
        embedding = embedder.embed_query(text)

        assert embedding.shape == (1, 384)
        assert embedding.dtype == np.float32

    def test_embed_multiple_texts(
        self, embedder: EmbeddingService, sample_texts: list[str]
    ) -> None:
        """Test embedding multiple text strings."""
        embeddings = embedder.embed(sample_texts, batch_size=32)

        assert embeddings.shape == (len(sample_texts), 384)
        assert embeddings.dtype == np.float32

    def test_embeddings_are_l2_normalized(
        self, embedder: EmbeddingService, sample_texts: list[str]
    ) -> None:
        """Test that embeddings are L2-normalized."""
        embeddings = embedder.embed(sample_texts, batch_size=32)

        for i, embedding in enumerate(embeddings):
            norm = np.linalg.norm(embedding)
            assert norm == pytest.approx(1.0, abs=1e-5), (
                f"Embedding {i} is not L2-normalized (norm={norm})"
            )

    def test_batch_embedding_respects_batch_size(
        self, embedder: EmbeddingService
    ) -> None:
        """Test that batch_size parameter is respected."""
        # Create 100 texts
        texts = [f"Tactical incident {i}" for i in range(100)]

        # Embed with a small batch size
        embeddings = embedder.embed(texts, batch_size=10)

        # Verify we got 100 embeddings
        assert embeddings.shape == (100, 384)

    def test_query_and_document_embeddings_orthogonal(
        self, embedder: EmbeddingService
    ) -> None:
        """Test that query and document embeddings can be compared with inner product."""
        query = "Search for tactical incidents"
        documents = [
            "Mortar attack with casualties",
            "Patrol engagement in forest",
            "Air strike on enemy position",
            "Ambush in open terrain",
        ]

        query_embedding = embedder.embed_query(query)
        doc_embeddings = embedder.embed(documents, batch_size=10)

        # Compute dot product between query and each document
        similarities = query_embedding @ doc_embeddings.T

        # All should be non-negative (cosine similarity of normalized vectors)
        assert np.all(similarities >= -1e-10), "Similarities should be non-negative"

        # Different documents should have different similarities
        assert len(np.unique(similarities)) > 1, (
            "Documents should have different similarities"
        )

    def test_emoji_handling(self, embedder: EmbeddingService) -> None:
        """Test that emojis are handled correctly during embedding."""
        # Some sentence-transformers models handle emojis, some don't
        text = "Tactical 🎯 engagement in dense jungle 🌳"
        embedding = embedder.embed_query(text)

        # Should still produce a valid embedding
        assert embedding.shape == (1, 384)
        norm = np.linalg.norm(embedding)
        assert norm == pytest.approx(1.0, abs=1e-5)
