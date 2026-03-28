"""Auto-Tagger -- automatically tags conversations and memories with topics."""

from __future__ import annotations

import re
import logging
from collections import Counter
from typing import Optional

from .store import MemoryStore

logger = logging.getLogger("mnemosyne.tagger")

TAGS_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory_tags (
    entry_id INTEGER NOT NULL,
    tag TEXT NOT NULL,
    confidence REAL DEFAULT 0.5,
    PRIMARY KEY (entry_id, tag)
);

CREATE INDEX IF NOT EXISTS idx_tags_tag ON memory_tags(tag);
"""

# Topic classification keywords
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "coding": ["code", "function", "class", "bug", "error", "python", "javascript", "api", "git", "deploy"],
    "ai": ["model", "llm", "agent", "neural", "training", "embedding", "transformer", "ollama", "claude"],
    "business": ["revenue", "customer", "market", "strategy", "growth", "startup", "funding", "pitch"],
    "finance": ["price", "trading", "portfolio", "investment", "profit", "loss", "market", "stock", "crypto"],
    "design": ["ui", "ux", "layout", "design", "color", "font", "wireframe", "figma"],
    "data": ["database", "sql", "query", "analytics", "dashboard", "metrics", "data"],
    "devops": ["docker", "kubernetes", "deploy", "ci/cd", "pipeline", "server", "cloud"],
    "writing": ["blog", "article", "content", "draft", "edit", "publish", "newsletter"],
    "personal": ["life", "hobby", "health", "exercise", "travel", "food", "family"],
    "planning": ["plan", "roadmap", "milestone", "timeline", "goal", "objective", "strategy"],
}


class AutoTagger:
    """Automatically tags memory entries with topic labels."""

    def __init__(self, store: MemoryStore):
        self.store = store

    async def initialize(self):
        await self.store.db.executescript(TAGS_SCHEMA)
        await self.store.db.commit()

    def detect_tags(self, text: str, max_tags: int = 3) -> list[tuple[str, float]]:
        """Detect topic tags from text. Returns [(tag, confidence)]."""
        lower = text.lower()
        scores: dict[str, float] = {}

        for tag, keywords in TOPIC_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw in lower)
            if matches > 0:
                scores[tag] = min(1.0, matches * 0.25)

        # Sort by score, return top N
        sorted_tags = sorted(scores.items(), key=lambda x: -x[1])
        return sorted_tags[:max_tags]

    async def tag_entry(self, entry_id: int, text: str):
        """Auto-tag a memory entry."""
        tags = self.detect_tags(text)
        for tag, confidence in tags:
            try:
                await self.store.db.execute(
                    """INSERT INTO memory_tags (entry_id, tag, confidence)
                       VALUES (?, ?, ?)
                       ON CONFLICT(entry_id, tag) DO UPDATE SET confidence = ?""",
                    (entry_id, tag, confidence, confidence),
                )
            except Exception:
                pass
        if tags:
            await self.store.db.commit()

    async def search_by_tag(self, tag: str, limit: int = 20) -> list[int]:
        """Get entry IDs matching a tag."""
        rows = await self.store.db.execute_fetchall(
            """SELECT entry_id FROM memory_tags
               WHERE tag = ? ORDER BY confidence DESC LIMIT ?""",
            (tag, limit),
        )
        return [r[0] for r in rows]

    async def get_tag_cloud(self) -> dict[str, int]:
        """Get all tags with their counts."""
        rows = await self.store.db.execute_fetchall(
            "SELECT tag, COUNT(*) FROM memory_tags GROUP BY tag ORDER BY COUNT(*) DESC"
        )
        return {r[0]: r[1] for r in rows}

    async def get_entry_tags(self, entry_id: int) -> list[str]:
        """Get tags for a specific entry."""
        rows = await self.store.db.execute_fetchall(
            "SELECT tag FROM memory_tags WHERE entry_id = ? ORDER BY confidence DESC",
            (entry_id,),
        )
        return [r[0] for r in rows]
