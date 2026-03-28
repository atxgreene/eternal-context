"""Predictive Retrieval — momentum-based prediction of next query direction."""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from .embeddings import EmbeddingEngine


class PredictiveRetriever:
    """Computes a 'momentum embedding' from recent messages to predict next query.

    The momentum vector points in the direction the conversation is heading,
    allowing pre-retrieval of relevant context before the user even asks.
    """

    def __init__(
        self,
        embeddings: EmbeddingEngine,
        momentum_window: int = 3,
        momentum_weight: float = 0.3,
    ):
        self.embeddings = embeddings
        self.window = momentum_window
        self.weight = momentum_weight
        self._recent_embeddings: deque[np.ndarray] = deque(maxlen=momentum_window + 1)

    def update(self, embedding: np.ndarray):
        """Add a new embedding to the momentum window."""
        self._recent_embeddings.append(embedding.copy())

    def compute_momentum(self) -> Optional[np.ndarray]:
        """Compute the momentum vector (weighted average of recent embedding deltas).

        Momentum = weighted average of (embedding[i] - embedding[i-1]) for recent turns.
        This captures the direction of topic drift.
        """
        if len(self._recent_embeddings) < 2:
            return None

        embeddings = list(self._recent_embeddings)
        deltas = []
        weights = []
        for i in range(1, len(embeddings)):
            delta = embeddings[i] - embeddings[i - 1]
            # More recent deltas get higher weight
            w = i / len(embeddings)
            deltas.append(delta)
            weights.append(w)

        if not deltas:
            return None

        # Weighted average of deltas
        weights = np.array(weights, dtype=np.float32)
        weights /= weights.sum()
        momentum = sum(w * d for w, d in zip(weights, deltas))

        # Normalize
        norm = np.linalg.norm(momentum)
        if norm > 0:
            momentum = momentum / norm

        return momentum

    def predict_query_embedding(self, current_embedding: np.ndarray) -> np.ndarray:
        """Blend current query embedding with momentum prediction.

        predicted = (1 - weight) * current + weight * (current + momentum)
        This nudges retrieval slightly toward where the conversation is heading.
        """
        momentum = self.compute_momentum()
        if momentum is None:
            return current_embedding

        predicted = (1 - self.weight) * current_embedding + self.weight * (current_embedding + momentum)

        # Re-normalize
        norm = np.linalg.norm(predicted)
        if norm > 0:
            predicted = predicted / norm

        return predicted.astype(np.float32)
