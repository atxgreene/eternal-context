"""Forgetting Curves — Ebbinghaus spaced repetition for natural memory decay."""

from __future__ import annotations

import logging
import math
from datetime import datetime

from .store import MemoryStore

logger = logging.getLogger("mnemosyne.forgetting")


class ForgettingCurve:
    """Implements Ebbinghaus-style forgetting: frequently-accessed entries last longer.

    Retention = e^(-t / (half_life * boost_factor^access_count))
    """

    def __init__(
        self,
        store: MemoryStore,
        base_half_life_hours: float = 24.0,
        access_boost_factor: float = 1.5,
    ):
        self.store = store
        self.base_half_life = base_half_life_hours
        self.boost_factor = access_boost_factor

    def compute_retention(self, age_hours: float, access_count: int) -> float:
        """Compute retention probability for an entry.

        R = e^(-t / (half_life * boost^access_count))
        """
        effective_half_life = self.base_half_life * (self.boost_factor ** min(access_count, 10))
        if effective_half_life <= 0:
            return 0.0
        return math.exp(-age_hours / effective_half_life)

    async def apply_forgetting(self):
        """Update recency scores based on forgetting curves for all entries."""
        entries = await self.store.get_entries(limit=10000)
        now = datetime.utcnow()
        updated = 0

        for entry in entries:
            try:
                created = datetime.fromisoformat(entry.created_at)
                age_hours = (now - created).total_seconds() / 3600
            except (ValueError, TypeError):
                continue

            retention = self.compute_retention(age_hours, entry.access_count)
            # Only update if retention differs significantly from stored recency
            if abs(retention - entry.recency) > 0.05:
                await self.store.db.execute(
                    "UPDATE memory_entries SET recency = ? WHERE id = ?",
                    (max(0.01, retention), entry.id),
                )
                updated += 1

        if updated > 0:
            await self.store.db.commit()
            logger.debug(f"Updated retention for {updated} entries")

    async def evict_forgotten(self, threshold: float = 0.1) -> int:
        """Delete entries with retention below threshold. Returns count deleted."""
        entries = await self.store.get_entries(limit=10000)
        now = datetime.utcnow()
        to_delete = []

        for entry in entries:
            # Never evict high-importance or recently-created entries
            if entry.importance > 0.8:
                continue
            if entry.role == "memory":
                continue  # Don't evict extracted memories

            try:
                created = datetime.fromisoformat(entry.created_at)
                age_hours = (now - created).total_seconds() / 3600
            except (ValueError, TypeError):
                continue

            if age_hours < 1.0:
                continue  # Don't evict anything less than 1 hour old

            retention = self.compute_retention(age_hours, entry.access_count)
            if retention < threshold:
                to_delete.append(entry.id)

        if to_delete:
            await self.store.delete_entries(to_delete)
            logger.info(f"Evicted {len(to_delete)} forgotten entries (retention < {threshold})")

        return len(to_delete)
