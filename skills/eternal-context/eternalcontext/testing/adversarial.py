"""Adversarial Context Testing — contradiction detection and memory auditing."""

from __future__ import annotations

import logging
import random
from typing import Optional

import numpy as np

from ..memory.embeddings import EmbeddingEngine
from ..memory.store import MemoryEntry, MemoryStore
from ..models.base import BaseModel

logger = logging.getLogger("mnemosyne.adversarial")


class AdversarialTester:
    """Built-in test harness for memory integrity, contradiction detection, and stress testing."""

    def __init__(
        self,
        store: MemoryStore,
        embeddings: EmbeddingEngine,
        model: Optional[BaseModel] = None,
    ):
        self.store = store
        self.embeddings = embeddings
        self.model = model

    async def detect_contradictions(self) -> list[tuple[MemoryEntry, MemoryEntry, str]]:
        """Find pairs of entries that may contradict each other.

        Uses embedding similarity + heuristic contradiction indicators.
        """
        entries = await self.store.get_entries(limit=1000)
        if len(entries) < 2:
            return []

        contradictions = []
        # Check pairs with high semantic similarity but opposing sentiment
        negation_words = {"not", "no", "never", "don't", "doesn't", "isn't", "wasn't", "can't", "won't"}

        for i in range(len(entries)):
            for j in range(i + 1, min(i + 50, len(entries))):  # Limit pairwise checks
                e1, e2 = entries[i], entries[j]
                if e1.embedding is None or e2.embedding is None:
                    continue

                sim = EmbeddingEngine.cosine_similarity(e1.embedding, e2.embedding)
                if sim < 0.5:
                    continue  # Not similar enough to be about the same topic

                # Check for negation asymmetry
                words1 = set(e1.content.lower().split())
                words2 = set(e2.content.lower().split())
                neg1 = words1 & negation_words
                neg2 = words2 & negation_words

                if bool(neg1) != bool(neg2):
                    # One has negation, the other doesn't — potential contradiction
                    reason = f"Similar topic (sim={sim:.2f}) but opposing sentiment"
                    contradictions.append((e1, e2, reason))

        return contradictions

    async def resolve_conflict(
        self, entry_a: MemoryEntry, entry_b: MemoryEntry
    ) -> MemoryEntry:
        """Resolve a contradiction by keeping the more reliable entry.

        Reliability = importance * recency * (1 + log(access_count + 1))
        """
        import math

        def reliability(e: MemoryEntry) -> float:
            return e.importance * e.recency * (1 + math.log(e.access_count + 1))

        if reliability(entry_a) >= reliability(entry_b):
            keep, discard = entry_a, entry_b
        else:
            keep, discard = entry_b, entry_a

        # Mark the discarded entry with lower importance rather than deleting
        await self.store.adjust_importance([discard.id], -0.3)
        logger.info(f"Resolved conflict: kept #{keep.id}, penalized #{discard.id}")
        return keep

    async def inject_contradiction(self, topic: str) -> tuple[int, int]:
        """Inject a deliberate contradiction for testing."""
        emb1 = self.embeddings.encode_one(f"The {topic} is true and confirmed")
        emb2 = self.embeddings.encode_one(f"The {topic} is false and denied")

        id1 = await self.store.add_entry(
            content=f"[TEST] The {topic} is true and confirmed",
            role="memory", importance=0.5, embedding=emb1,
            token_count=10, metadata={"test": True},
        )
        id2 = await self.store.add_entry(
            content=f"[TEST] The {topic} is false and denied",
            role="memory", importance=0.5, embedding=emb2,
            token_count=10, metadata={"test": True},
        )
        return id1, id2

    async def run_full_audit(self) -> dict:
        """Run a comprehensive memory audit."""
        stats = await self.store.get_stats()
        contradictions = await self.detect_contradictions()

        # Check for orphaned embeddings (entries without embeddings in DB)
        entries = await self.store.get_entries(limit=10000)
        # Query DB directly since get_entries uses LEFT JOIN which may not load embeddings
        orphan_rows = await self.store.db.execute_fetchall(
            """SELECT COUNT(*) FROM memory_entries e
               WHERE NOT EXISTS (SELECT 1 FROM embeddings emb WHERE emb.entry_id = e.id)"""
        )
        orphaned = orphan_rows[0][0] if orphan_rows else 0

        # Check for zero-importance entries
        zero_importance = sum(1 for e in entries if e.importance <= 0.01)

        # Check for very long entries that should have been compressed
        oversized = sum(1 for e in entries if e.token_count > 1000 and e.tier == 1)

        return {
            "total_entries": stats.total_entries,
            "tier1": stats.tier1_entries,
            "tier2": stats.tier2_entries,
            "tier3_anchors": stats.tier3_anchors,
            "contradictions_found": len(contradictions),
            "orphaned_embeddings": orphaned,
            "zero_importance": zero_importance,
            "oversized_tier1": oversized,
            "health": "OK" if len(contradictions) == 0 and orphaned == 0 else "NEEDS_ATTENTION",
        }

    async def stress_test_retrieval(self, n_queries: int = 100) -> dict:
        """Generate random queries and measure retrieval quality."""
        import time

        entries = await self.store.get_entries(limit=1000)
        if not entries:
            return {"error": "No entries to test against"}

        # Generate random query embeddings from existing entries
        latencies = []
        hit_counts = []

        for _ in range(n_queries):
            entry = random.choice(entries)
            query = entry.content[:50]
            query_emb = self.embeddings.encode_one(query)

            start = time.perf_counter()
            from ..memory.retriever import MemoryRetriever
            retriever = MemoryRetriever(self.store, self.embeddings)
            results = await retriever.retrieve(query, query_emb, k=5)
            elapsed = (time.perf_counter() - start) * 1000

            latencies.append(elapsed)
            hit_counts.append(len(results))

        return {
            "queries": n_queries,
            "avg_latency_ms": sum(latencies) / len(latencies),
            "max_latency_ms": max(latencies),
            "p95_latency_ms": sorted(latencies)[int(n_queries * 0.95)],
            "avg_hits": sum(hit_counts) / len(hit_counts),
            "zero_hit_rate": sum(1 for h in hit_counts if h == 0) / n_queries,
        }
