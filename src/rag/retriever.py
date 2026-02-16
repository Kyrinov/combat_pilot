from __future__ import annotations

from typing import Optional
import structlog

from src.rag.embedder import EmbeddingService
from src.rag.index import FAISSIndex

logger = structlog.get_logger()


class Retriever:
    """Retrieve relevant historical records for a tactical query."""

    def __init__(
        self,
        index: FAISSIndex,
        embedder: EmbeddingService,
    ):
        self.index = index
        self.embedder = embedder

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search for relevant records."""
        query_embedding = self.embedder.embed_query(query)
        results = self.index.search(query_embedding, top_k=top_k)
        logger.info("retrieval_complete", query_length=len(query), results=len(results))
        return results

    def format_context(self, results: list[dict]) -> str:
        """Format retrieval results as context text for the LLM prompt.

        Returns a string suitable for injecting into the {rag_context} placeholder
        in prompts/system_base.md.
        """
        if not results:
            return "No relevant historical records found in the knowledge base."

        lines = []
        for i, r in enumerate(results, 1):
            score = r.get("score", 0)
            text = r.get("text", "")
            source = r.get("source", "unknown")
            lines.append(f"[{i}] (score={score:.3f}, source={source}) {text}")

        return "\n".join(lines)
