from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import structlog

logger = structlog.get_logger()


class FAISSIndex:
    """FAISS vector index with metadata storage."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[dict] = []

    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """Add embeddings and their metadata to the index."""
        self.index.add(embeddings.astype(np.float32))
        self.metadata.extend(metadata)
        logger.info("index_updated", total_vectors=self.index.ntotal)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """Search for the top-k most similar vectors."""
        scores, indices = self.index.search(
            query_embedding.astype(np.float32).reshape(1, -1), top_k
        )
        results = []
        for i in range(top_k):
            idx = indices[0][i]
            if idx == -1:
                continue
            results.append(
                {
                    "score": float(scores[0][i]),
                    **self.metadata[idx],
                }
            )
        return results

    def save(self, directory: str) -> None:
        """Save index and metadata to disk."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "metadata.json", "w") as f:
            json.dump(self.metadata, f)
        logger.info("index_saved", path=directory, vectors=self.index.ntotal)

    def load(self, directory: str) -> None:
        """Load index and metadata from disk (instance method)."""
        path = Path(directory)
        self.index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "metadata.json") as f:
            self.metadata = json.load(f)
        logger.info("index_loaded", path=directory, vectors=self.index.ntotal)

    @classmethod
    def from_disk(cls, directory: str) -> FAISSIndex:
        """Load a saved index from disk.

        Args:
            directory: Path to directory containing index.faiss and metadata.json.

        Returns:
            FAISSIndex instance with loaded data.
        """
        path = Path(directory)
        index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "metadata.json") as f:
            metadata = json.load(f)
        obj = cls(dimension=index.d)
        obj.index = index
        obj.metadata = metadata
        logger.info("index_loaded", path=directory, vectors=index.ntotal)
        return obj

    @property
    def size(self) -> int:
        return self.index.ntotal
