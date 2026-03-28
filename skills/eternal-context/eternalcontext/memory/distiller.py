"""Memory Distiller — LLM-powered summarization for tier 2 → tier 3 promotion."""

from __future__ import annotations

import logging
from typing import Optional

from .embeddings import EmbeddingEngine
from .store import MemoryEntry
from ..models.base import BaseModel, Message

logger = logging.getLogger("mnemosyne.distiller")


class MemoryDistiller:
    """Uses a local LLM to generate high-quality summaries for memory anchors.

    Replaces the heuristic phrase-concatenation approach with coherent,
    LLM-generated distillations that preserve key facts and relationships.
    """

    def __init__(self, model: BaseModel, embeddings: EmbeddingEngine):
        self.model = model
        self.embeddings = embeddings

    async def distill(self, entries: list[MemoryEntry]) -> str:
        """Generate a concise summary from a batch of memory entries."""
        if not entries:
            return ""

        # Build input from entry contents
        fragments = []
        for i, entry in enumerate(entries):
            content = entry.compressed_content or entry.content
            fragments.append(f"{i+1}. [{entry.role}] {content[:200]}")

        input_text = "\n".join(fragments)

        prompt = [
            Message(
                role="system",
                content=(
                    "You are a memory distillation engine. Summarize the following "
                    "conversation fragments into a concise knowledge summary (2-4 sentences). "
                    "Preserve key facts, names, decisions, and relationships. "
                    "Do not add information that isn't in the fragments."
                ),
            ),
            Message(role="user", content=input_text),
        ]

        try:
            response = await self.model.generate(prompt)
            summary = response.text.strip()
            return summary[:500]
        except Exception as e:
            logger.debug(f"Distillation failed, using heuristic: {e}")
            return self._heuristic_fallback(entries)

    async def distill_with_entities(
        self, entries: list[MemoryEntry]
    ) -> tuple[str, list[str]]:
        """Distill and also extract named entities from the summary."""
        summary = await self.distill(entries)

        # Extract entities (capitalized multi-char words)
        entities = set()
        for word in summary.split():
            cleaned = word.rstrip(".,!?;:'\"")
            if cleaned and cleaned[0].isupper() and len(cleaned) > 2:
                entities.add(cleaned)

        # Also extract from original entries
        for entry in entries:
            for word in entry.content.split():
                cleaned = word.rstrip(".,!?;:'\"")
                if cleaned and cleaned[0].isupper() and len(cleaned) > 3:
                    entities.add(cleaned)

        return summary, list(entities)

    @staticmethod
    def _heuristic_fallback(entries: list[MemoryEntry]) -> str:
        """Fallback when LLM is unavailable."""
        parts = []
        for entry in entries:
            content = entry.compressed_content or entry.content
            parts.append(content[:100])
        return " | ".join(parts)[:500]
