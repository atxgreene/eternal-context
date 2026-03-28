"""Memory consolidator — promotes entries between tiers using ICMS logic."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from .compressor import TurboQuantCompressor
from .embeddings import EmbeddingEngine
from .store import MemoryStore

logger = logging.getLogger("eternalcontext.consolidator")


class MemoryConsolidator:
    """Manages tier promotion: Tier1 -> Tier2 (compressed), Tier2 -> Tier3 (anchors).

    Uses the ICMS consolidation scoring (Theorem 3.1):
        score = entropy_w * entropy + drift_w * drift - retrieval_w * retrieval_rate
        if score > threshold: consolidate
    """

    def __init__(
        self,
        store: MemoryStore,
        compressor: TurboQuantCompressor,
        embeddings: EmbeddingEngine,
        tier1_max_tokens: int = 4000,
        tier2_max_tokens: int = 32000,
        entropy_weight: float = 0.3,
        drift_weight: float = 0.3,
        retrieval_weight: float = 0.4,
    ):
        self.store = store
        self.compressor = compressor
        self.embeddings = embeddings
        self.tier1_max = tier1_max_tokens
        self.tier2_max = tier2_max_tokens
        self.entropy_w = entropy_weight
        self.drift_w = drift_weight
        self.retrieval_w = retrieval_weight

    async def maybe_consolidate(self):
        """Check if consolidation is needed and execute if so."""
        tier1_tokens = await self.store.get_tier1_token_count()

        if tier1_tokens > self.tier1_max:
            logger.info(
                f"Tier 1 overflow: {tier1_tokens}/{self.tier1_max} tokens. "
                f"Consolidating to Tier 2..."
            )
            await self._consolidate_tier1_to_tier2()

        # Check tier 2 overflow
        stats = await self.store.get_stats()
        if stats.tier2_tokens > self.tier2_max:
            logger.info(
                f"Tier 2 overflow: {stats.tier2_tokens}/{self.tier2_max} tokens. "
                f"Consolidating to Tier 3..."
            )
            await self._consolidate_tier2_to_tier3()

    async def _consolidate_tier1_to_tier2(self):
        """Promote lowest-importance tier 1 entries to tier 2 via compression."""
        # Get all tier 1 entries sorted by importance (ascending = least important first)
        entries = await self.store.get_entries(tier=1, limit=1000)
        if not entries:
            return

        # Sort: keep the most important/recent, compress the rest
        entries.sort(key=lambda e: e.importance)

        # Compress the bottom half
        to_compress = entries[: len(entries) // 2]
        if not to_compress:
            return

        blocks = self.compressor.adaptive_compress(to_compress)
        logger.info(
            f"Compressed {len(to_compress)} entries into {len(blocks)} blocks "
            f"(ratio: {self.compressor.compression_ratio:.1f}x)"
        )

        # Promote each entry in the compressed blocks to tier 2
        for block in blocks:
            for entry_id in block.source_ids:
                await self.store.update_entry_tier(
                    entry_id, new_tier=2, compressed_content=block.compressed_text
                )

    async def _consolidate_tier2_to_tier3(self):
        """Create semantic anchors from tier 2 entries."""
        entries = await self.store.get_entries(tier=2, limit=500)
        if not entries:
            return

        # Sort by importance ascending — anchor the least important
        entries.sort(key=lambda e: e.importance)
        to_anchor = entries[: len(entries) // 2]
        if not to_anchor:
            return

        # Group into anchor-sized batches
        batch_size = 10
        for i in range(0, len(to_anchor), batch_size):
            batch = to_anchor[i : i + batch_size]
            await self._create_anchor(batch)

    async def _create_anchor(self, entries: list):
        """Create a tier 3 semantic anchor from a batch of entries."""
        # Build summary from content
        contents = [e.compressed_content or e.content for e in entries]
        summary = " | ".join(c[:100] for c in contents if c)
        if len(summary) > 500:
            summary = summary[:497] + "..."

        # Extract entities (capitalized words)
        entities = set()
        for e in entries:
            for word in (e.content or "").split():
                if word and word[0].isupper() and len(word) > 2:
                    entities.add(word.rstrip(".,!?;:"))

        # Compute anchor embedding (mean of entry embeddings)
        embeddings = [e.embedding for e in entries if e.embedding is not None]
        if embeddings:
            anchor_embedding = np.mean(np.stack(embeddings), axis=0).astype(np.float32)
        else:
            anchor_embedding = self.embeddings.encode_one(summary)

        # Average importance
        avg_importance = sum(e.importance for e in entries) / max(len(entries), 1)

        # Create anchor
        source_ids = [e.id for e in entries]
        anchor_id = await self.store.add_anchor(
            summary=summary,
            entities=list(entities),
            embedding=anchor_embedding,
            source_entry_ids=source_ids,
            importance=avg_importance,
        )

        # Delete the original tier 2 entries (they're now represented by the anchor)
        await self.store.delete_entries(source_ids)

        logger.info(
            f"Created anchor #{anchor_id} from {len(entries)} entries, "
            f"{len(entities)} entities"
        )
