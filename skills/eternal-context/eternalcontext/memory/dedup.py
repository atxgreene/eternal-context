"""Memory Deduplicator — merges similar memories to prevent bloat."""

from __future__ import annotations

import json
import logging
from typing import Optional

import numpy as np

from .embeddings import EmbeddingEngine
from .store import MemoryStore

logger = logging.getLogger("mnemosyne.dedup")


class MemoryDeduplicator:
    """Finds and merges memory entries with cosine similarity > threshold."""

    def __init__(
        self,
        store: MemoryStore,
        embeddings: EmbeddingEngine,
        threshold: float = 0.9,
    ):
        self.store = store
        self.embeddings = embeddings
        self.threshold = threshold

    async def find_duplicates(
        self, tier: Optional[int] = None
    ) -> list[tuple[int, int, float]]:
        """Find pairs of entries with similarity > threshold."""
        all_embeds = await self.store.get_all_embeddings(tier=tier)
        if len(all_embeds) < 2:
            return []

        ids = [eid for eid, _ in all_embeds]
        matrix = np.array([vec for _, vec in all_embeds], dtype=np.float32)

        # Normalize for fast cosine computation
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1e-10, norms)
        normalized = matrix / norms

        # Compute pairwise similarities (upper triangle only)
        pairs = []
        n = len(ids)
        # Process in chunks to avoid memory issues with large matrices
        chunk_size = min(500, n)
        for i in range(0, n, chunk_size):
            chunk = normalized[i : i + chunk_size]
            sims = chunk @ normalized.T
            for ci in range(chunk.shape[0]):
                gi = i + ci  # Global index
                for j in range(gi + 1, n):
                    if sims[ci, j] > self.threshold:
                        pairs.append((ids[gi], ids[j], float(sims[ci, j])))

        return pairs

    async def merge_pair(self, entry_id_1: int, entry_id_2: int):
        """Merge two entries: keep the one with higher importance, delete the other."""
        entry1 = await self.store.get_entry_by_id(entry_id_1)
        entry2 = await self.store.get_entry_by_id(entry_id_2)
        if not entry1 or not entry2:
            return

        # Keep the more important one
        if entry1.importance >= entry2.importance:
            keep, discard = entry1, entry2
        else:
            keep, discard = entry2, entry1

        # Boost the kept entry's importance slightly (it was validated by duplication)
        await self.store.adjust_importance([keep.id], 0.05)

        # Delete the duplicate
        await self.store.delete_entries([discard.id])

    async def deduplicate(self, tier: Optional[int] = None) -> int:
        """Run full dedup pass. Returns number of entries merged."""
        pairs = await self.find_duplicates(tier=tier)
        if not pairs:
            return 0

        # Sort by similarity descending — merge most similar first
        pairs.sort(key=lambda x: x[2], reverse=True)

        merged_ids = set()
        merge_count = 0
        for id1, id2, sim in pairs:
            # Skip if either was already merged
            if id1 in merged_ids or id2 in merged_ids:
                continue
            await self.merge_pair(id1, id2)
            merged_ids.add(min(id1, id2))  # Track the discarded ID
            merge_count += 1

        return merge_count
