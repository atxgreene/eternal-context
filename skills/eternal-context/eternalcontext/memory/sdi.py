"""Semantic Density Index — intelligent context selection for prompt building."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .embeddings import EmbeddingEngine
from .retriever import MemoryRetriever, RetrievalResult
from .store import MemoryEntry, MemoryStore


@dataclass
class SDIScore:
    entry: MemoryEntry
    score: float
    components: dict  # Breakdown of score components


class SDIContextBuilder:
    """Uses the Semantic Density Index to select optimal context for prompts."""

    def __init__(
        self,
        store: MemoryStore,
        embeddings: EmbeddingEngine,
        retriever: MemoryRetriever,
        weights: Optional[dict] = None,
    ):
        self.store = store
        self.embeddings = embeddings
        self.retriever = retriever
        self.weights = weights or {
            "importance": 0.4,
            "recency": 0.2,
            "uniqueness": 0.2,
            "relevance": 0.2,
        }

    def compute_sdi(
        self,
        entry: MemoryEntry,
        query_embedding: np.ndarray,
        max_age_seconds: float = 3600.0,
    ) -> SDIScore:
        """Compute the SDI score for a single entry relative to a query."""
        # Importance: stored importance score
        importance = entry.importance

        # Recency: exponential decay based on age
        try:
            from datetime import datetime
            created = datetime.fromisoformat(entry.created_at)
            age_seconds = (datetime.utcnow() - created).total_seconds()
            recency = max(0.0, 1.0 - (age_seconds / max(max_age_seconds, 1.0)))
        except (ValueError, TypeError):
            recency = entry.recency

        # Uniqueness: stored uniqueness (can be updated by dedup checks)
        uniqueness = entry.uniqueness

        # Relevance: cosine similarity to query
        if entry.embedding is not None:
            relevance = EmbeddingEngine.cosine_similarity(query_embedding, entry.embedding)
            relevance = max(0.0, relevance)  # Clamp negative similarities
        else:
            relevance = 0.0

        # Weighted combination
        score = (
            self.weights["importance"] * importance
            + self.weights["recency"] * recency
            + self.weights["uniqueness"] * uniqueness
            + self.weights["relevance"] * relevance
        )

        return SDIScore(
            entry=entry,
            score=score,
            components={
                "importance": importance,
                "recency": recency,
                "uniqueness": uniqueness,
                "relevance": relevance,
            },
        )

    async def select_context(
        self,
        query: str,
        query_embedding: np.ndarray,
        budget_tokens: int = 3000,
        weight_overrides: Optional[dict] = None,
    ) -> list[MemoryEntry]:
        """Select the most relevant context within a token budget using SDI.

        Args:
            weight_overrides: Optional dict to temporarily override SDI weights
                for task-scoped context injection (Phase 4).
        """
        # Temporarily apply weight overrides if provided
        original_weights = self.weights.copy()
        if weight_overrides:
            self.weights = {**self.weights, **weight_overrides}

        # Retrieve candidates from all tiers
        candidates = await self.retriever.retrieve(query, query_embedding, k=30)

        if not candidates:
            self.weights = original_weights
            return []

        # Score each candidate with SDI
        scored: list[SDIScore] = []
        for result in candidates:
            sdi = self.compute_sdi(result.entry, query_embedding)
            # Boost score with retrieval score
            sdi.score = 0.6 * sdi.score + 0.4 * result.score
            scored.append(sdi)

        # Sort by SDI score descending
        scored.sort(key=lambda s: s.score, reverse=True)

        # Greedy selection within token budget
        selected: list[MemoryEntry] = []
        tokens_used = 0
        for sdi_score in scored:
            entry_tokens = sdi_score.entry.token_count or (len(sdi_score.entry.content) // 4)
            if tokens_used + entry_tokens > budget_tokens:
                continue
            selected.append(sdi_score.entry)
            tokens_used += entry_tokens

        # Restore original weights
        self.weights = original_weights

        return selected

    def build_context_prompt(self, entries: list[MemoryEntry]) -> str:
        """Format selected memory entries into a context block for the system prompt."""
        if not entries:
            return ""

        lines = ["[Relevant memory context]"]
        for entry in entries:
            role_tag = entry.role.upper() if entry.role != "memory" else "MEMORY"
            content = entry.compressed_content or entry.content
            # Truncate very long entries
            if len(content) > 500:
                content = content[:497] + "..."
            lines.append(f"[{role_tag} | {entry.created_at[:16]}] {content}")
        lines.append("[End memory context]")

        return "\n".join(lines)

    async def update_weights(self, feedback_score: float):
        """Update SDI weights based on quality feedback. Simple gradient step."""
        # Load recent weights from DB for continuity
        lr = 0.01
        # Nudge weights toward better performance
        # Positive feedback: reinforce current weights
        # Negative feedback: distribute more evenly
        if feedback_score > 0.7:
            # Good performance — small reinforcement, no change needed
            pass
        else:
            # Poor performance — redistribute toward relevance
            delta = (0.7 - feedback_score) * lr
            self.weights["relevance"] = min(0.6, self.weights["relevance"] + delta)
            # Normalize
            total = sum(self.weights.values())
            self.weights = {k: v / total for k, v in self.weights.items()}

        # Persist to DB
        await self.store.db.execute(
            """INSERT INTO sdi_weights
               (importance_weight, recency_weight, uniqueness_weight, relevance_weight, feedback_score)
               VALUES (?, ?, ?, ?, ?)""",
            (
                self.weights["importance"],
                self.weights["recency"],
                self.weights["uniqueness"],
                self.weights["relevance"],
                feedback_score,
            ),
        )
        await self.store.db.commit()
