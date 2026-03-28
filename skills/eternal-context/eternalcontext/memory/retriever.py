"""Multi-strategy retrieval across all memory tiers."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .embeddings import EmbeddingEngine
from .store import MemoryEntry, MemoryStore


@dataclass
class RetrievalResult:
    entry: MemoryEntry
    score: float
    source: str  # "keyword", "semantic", "recent"


class MemoryRetriever:
    """Retrieves relevant memory entries using keyword + semantic search."""

    def __init__(self, store: MemoryStore, embeddings: EmbeddingEngine):
        self.store = store
        self.embeddings = embeddings

    async def retrieve(
        self,
        query: str,
        query_embedding: np.ndarray,
        k: int = 10,
        tier: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """Multi-strategy retrieval. Merges keyword and semantic results."""
        start = time.perf_counter()
        results: dict[int, RetrievalResult] = {}

        # Strategy 1: Keyword search
        keywords = [w for w in query.lower().split() if len(w) > 2]
        keyword_entries = await self.store.search_by_keywords(keywords, limit=k * 2)
        for i, entry in enumerate(keyword_entries):
            score = 1.0 - (i * 0.05)  # Rank-based scoring
            results[entry.id] = RetrievalResult(entry=entry, score=score, source="keyword")

        # Strategy 2: Semantic search (cosine similarity)
        all_embeds = await self.store.get_all_embeddings(tier=tier)
        if all_embeds:
            ids = [eid for eid, _ in all_embeds]
            matrix = np.array([vec for _, vec in all_embeds], dtype=np.float32)
            similarities = EmbeddingEngine.batch_cosine_similarity(query_embedding, matrix)

            # Get top-k by similarity
            top_indices = np.argsort(similarities)[::-1][:k * 2]
            for idx in top_indices:
                eid = ids[idx]
                sim = float(similarities[idx])
                if sim < 0.1:
                    continue
                if eid in results:
                    # Merge: boost score if found by both strategies
                    results[eid].score = min(1.0, results[eid].score + sim * 0.5)
                    results[eid].source = "keyword+semantic"
                else:
                    entry = await self.store.get_entry_by_id(eid)
                    if entry:
                        results[eid] = RetrievalResult(
                            entry=entry, score=sim, source="semantic"
                        )

        # Strategy 3: Anchor search (tier 3)
        anchor_embeds = await self.store.get_all_anchor_embeddings()
        if anchor_embeds:
            anchor_ids = [aid for aid, _ in anchor_embeds]
            anchor_matrix = np.array([vec for _, vec in anchor_embeds], dtype=np.float32)
            anchor_sims = EmbeddingEngine.batch_cosine_similarity(query_embedding, anchor_matrix)
            top_anchor_idx = np.argsort(anchor_sims)[::-1][:3]
            for idx in top_anchor_idx:
                sim = float(anchor_sims[idx])
                if sim < 0.2:
                    continue
                # Anchors contribute as synthetic entries for context
                anchors = await self.store.get_anchors(limit=100)
                for anchor in anchors:
                    if anchor.id == anchor_ids[idx]:
                        synthetic = MemoryEntry(
                            id=-anchor.id,  # Negative ID signals anchor
                            tier=3,
                            role="memory",
                            content=f"[Memory anchor] {anchor.summary}",
                            importance=anchor.importance,
                            recency=0.5,
                            uniqueness=0.8,
                            token_count=len(anchor.summary) // 4,
                            created_at=anchor.created_at,
                            embedding=anchor.embedding,
                        )
                        results[-anchor.id] = RetrievalResult(
                            entry=synthetic, score=sim * 0.8, source="anchor"
                        )
                        break

        # Sort by score and return top-k
        sorted_results = sorted(results.values(), key=lambda r: r.score, reverse=True)[:k]

        # Track access counts
        real_ids = [r.entry.id for r in sorted_results if r.entry.id > 0]
        if real_ids:
            await self.store.increment_access(real_ids)

        # Log latency
        elapsed_ms = (time.perf_counter() - start) * 1000
        await self.store.log_quality(
            precision=min(1.0, len(sorted_results) / max(k, 1)),
            fidelity=1.0,
            latency_ms=elapsed_ms,
        )

        return sorted_results
