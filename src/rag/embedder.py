from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
import structlog

logger = structlog.get_logger()


class EmbeddingService:
    """Generate embeddings using sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str | None = None):
        """Initialize embedding service.

        Args:
            model_name: HuggingFace model name.
            device: Device to use ("cuda", "cpu", or None for auto-detect).
                    When None, tries GPU first and falls back to CPU if the
                    CUDA architecture is unsupported (e.g. Jetson Orin sm_87
                    with a PyTorch build that only ships sm_80/sm_90).
        """
        resolved_device = device or self._detect_device()
        logger.info("loading_embedding_model", model=model_name, device=resolved_device)
        self.model = SentenceTransformer(model_name, device=resolved_device)
        self._dimension = self.model.get_sentence_embedding_dimension()

    @staticmethod
    def _detect_device() -> str:
        """Pick the best available device, with a CUDA compatibility check.

        CUDA is forward-compatible within a major arch: sm_80 code runs on
        sm_86, sm_89, etc. But sm_80 does NOT run on sm_87 (Orin) unless
        specifically compiled. We do a quick test tensor op to be sure.
        """
        try:
            import torch
            if torch.cuda.is_available():
                # The only reliable check: actually run a small op on GPU
                t = torch.zeros(1, device="cuda")
                _ = t + 1
                return "cuda"
        except Exception as e:
            logger.warning("cuda_test_failed", error=str(e), fallback="cpu")
        return "cpu"

    @property
    def dimension(self) -> int:
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError("Failed to get embedding dimension from model")
        return dim

    def embed(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        """Embed a list of text strings.

        Args:
            texts: List of strings to embed.
            batch_size: Batch size for encoding (256 is good for GPU).

        Returns:
            numpy array of shape (len(texts), dimension) with L2-normalized embeddings.
        """
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=batch_size,
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string.

        Returns:
            numpy array of shape (1, dimension).
        """
        return self.model.encode(
            [query],
            normalize_embeddings=True,
        )
