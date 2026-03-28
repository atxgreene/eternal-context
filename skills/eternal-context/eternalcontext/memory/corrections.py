"""Correction Learning -- stores and applies user corrections to avoid repeating mistakes."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Optional

from .store import MemoryStore
from .embeddings import EmbeddingEngine

logger = logging.getLogger("mnemosyne.corrections")

CORRECTIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    original TEXT NOT NULL,
    correction TEXT NOT NULL,
    rule TEXT,
    times_applied INTEGER DEFAULT 0,
    created_at TEXT DEFAULT (datetime('now'))
);
"""

# Patterns that indicate the user is correcting the agent
CORRECTION_PATTERNS = [
    r"(?:no,?\s+)?(?:actually|not quite|that's wrong|incorrect),?\s+(.+)",
    r"(?:i meant|i said|what i meant was)\s+(.+)",
    r"(?:please|you should)\s+(?:use|say|call it)\s+(.+?)(?:\s+instead)?(?:\.|$)",
    r"(?:it's|its|it is)\s+(.+?)(?:,?\s+not\s+.+)?$",
    r"(?:don't|do not|never)\s+(.+)",
    r"(?:always|make sure to|remember to)\s+(.+)",
]


@dataclass
class Correction:
    id: int
    original: str
    correction: str
    rule: str
    times_applied: int = 0


class CorrectionLearner:
    """Learns from user corrections to avoid repeating mistakes.

    When a user says "no, actually X" or "it's Y not Z", the learner:
    1. Stores the correction pattern
    2. Extracts a generalizable rule
    3. Injects the rule into future prompts to prevent recurrence
    """

    def __init__(self, store: MemoryStore, embeddings: EmbeddingEngine):
        self.store = store
        self.embeddings = embeddings

    async def initialize(self):
        await self.store.db.executescript(CORRECTIONS_SCHEMA)
        await self.store.db.commit()

    def detect_correction(self, user_msg: str, previous_response: str = "") -> Optional[str]:
        """Detect if the user is correcting the agent."""
        for pattern in CORRECTION_PATTERNS:
            match = re.search(pattern, user_msg, re.IGNORECASE)
            if match:
                return match.group(1).strip()[:300]
        return None

    async def store_correction(
        self, original: str, correction: str, user_msg: str
    ):
        """Store a correction and extract a rule."""
        # Generate a rule from the correction
        rule = self._extract_rule(original, correction, user_msg)

        await self.store.db.execute(
            "INSERT INTO corrections (original, correction, rule) VALUES (?, ?, ?)",
            (original[:500], correction[:500], rule[:300]),
        )
        await self.store.db.commit()
        logger.info(f"Learned correction: {rule[:60]}")

    def _extract_rule(self, original: str, correction: str, context: str) -> str:
        """Extract a generalizable rule from a correction."""
        # Simple: "When asked about X, prefer Y over Z"
        correction_lower = correction.lower()

        if "don't" in correction_lower or "do not" in correction_lower:
            return f"AVOID: {correction}"
        elif "always" in correction_lower or "make sure" in correction_lower:
            return f"ALWAYS: {correction}"
        elif "not" in correction_lower:
            return f"PREFER: {correction} (user corrected from: {original[:50]})"
        else:
            return f"LEARNED: {correction}"

    async def get_recent_corrections(self, limit: int = 10) -> list[Correction]:
        """Get recent corrections for prompt injection."""
        rows = await self.store.db.execute_fetchall(
            """SELECT id, original, correction, rule, times_applied
               FROM corrections ORDER BY id DESC LIMIT ?""",
            (limit,),
        )
        return [Correction(
            id=r[0], original=r[1], correction=r[2],
            rule=r[3] or "", times_applied=r[4],
        ) for r in rows]

    async def build_correction_context(self, limit: int = 5) -> str:
        """Build a context block of learned corrections for the system prompt."""
        corrections = await self.get_recent_corrections(limit)
        if not corrections:
            return ""

        lines = ["[Learned corrections - apply these rules]"]
        for c in corrections:
            if c.rule:
                lines.append(f"- {c.rule}")
        lines.append("[End corrections]")
        return "\n".join(lines)

    async def get_stats(self) -> dict:
        rows = await self.store.db.execute_fetchall(
            "SELECT COUNT(*), SUM(times_applied) FROM corrections"
        )
        return {
            "total_corrections": rows[0][0] if rows else 0,
            "times_applied": rows[0][1] or 0 if rows else 0,
        }
