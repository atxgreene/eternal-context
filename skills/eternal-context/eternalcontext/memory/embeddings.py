"""Local embedding engine using sentence-transformers. No API calls."""

from __future__ import annotations

import struct
from functools import lru_cache
from typing import Optional

import numpy as np


class EmbeddingEngine:
    """Wraps sentence-transformers for local embedding generation."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", dimension: int = 384):
        self.model_name = model_name
        self.dimension = dimension
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into embedding vectors. Returns (N, dimension) array."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        model = self._load_model()
        embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        """Encode a single text. Returns (dimension,) array."""
        return self.encode([text])[0]

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def batch_cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """Cosine similarity of query against each row in matrix. Returns (N,) array."""
        if matrix.shape[0] == 0:
            return np.array([], dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        query_norm = np.linalg.norm(query)
        # Avoid division by zero
        norms = np.where(norms == 0, 1e-10, norms)
        if query_norm == 0:
            return np.zeros(matrix.shape[0], dtype=np.float32)
        return (matrix @ query) / (norms * query_norm)

    @staticmethod
    def to_blob(vector: np.ndarray) -> bytes:
        """Serialize a float32 vector to bytes for SQLite BLOB storage."""
        return vector.astype(np.float32).tobytes()

    @staticmethod
    def from_blob(blob: bytes, dimension: int = 384) -> np.ndarray:
        """Deserialize bytes back to a float32 numpy array."""
        return np.frombuffer(blob, dtype=np.float32).copy()

    def estimate_tokens(self, text: str) -> int:
        """Rough token count estimate (~4 chars per token)."""
        return max(1, len(text) // 4)
