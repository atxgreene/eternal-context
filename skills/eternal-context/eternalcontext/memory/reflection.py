"""Memory Reflection — periodic self-reflection to distill learning."""

from __future__ import annotations

import logging
from typing import Optional

from .embeddings import EmbeddingEngine
from .store import MemoryStore
from ..models.base import BaseModel, Message

logger = logging.getLogger("mnemosyne.reflection")


class ReflectionEngine:
    """After every N turns, generates a 'What did I learn?' reflection anchor."""

    def __init__(
        self,
        store: MemoryStore,
        embeddings: EmbeddingEngine,
        model: BaseModel,
        interval_turns: int = 5,
        importance: float = 0.85,
    ):
        self.store = store
        self.embeddings = embeddings
        self.model = model
        self.interval = interval_turns
        self.importance = importance
        self._turn_count = 0

    async def maybe_reflect(self, recent_messages: list[Message]) -> Optional[str]:
        """Check if reflection is due and generate one if so."""
        self._turn_count += 1
        if self._turn_count % self.interval != 0:
            return None
        if len(recent_messages) < 4:
            return None

        reflection = await self.generate_reflection(recent_messages)
        if reflection:
            await self.store_reflection(reflection)
            logger.info(f"Generated reflection after {self._turn_count} turns")
        return reflection

    async def generate_reflection(self, messages: list[Message]) -> str:
        """Use the LLM to generate a self-reflection."""
        # Build a condensed transcript of recent turns
        recent = messages[-10:]
        transcript = "\n".join(
            f"{m.role}: {m.content[:150]}" for m in recent
        )

        prompt = [
            Message(
                role="system",
                content=(
                    "You are reflecting on a recent conversation. In 2-3 sentences, "
                    "summarize: What key facts did you learn? What patterns do you see? "
                    "What should you remember for future conversations? Be specific and concise."
                ),
            ),
            Message(role="user", content=f"Recent conversation:\n{transcript}"),
        ]

        try:
            response = await self.model.generate(prompt)
            return response.text.strip()[:500]
        except Exception as e:
            logger.debug(f"Reflection generation failed: {e}")
            # Heuristic fallback
            topics = set()
            for m in recent:
                for word in m.content.split():
                    if word and word[0].isupper() and len(word) > 3:
                        topics.add(word.rstrip(".,!?"))
            if topics:
                return f"Discussed topics: {', '.join(list(topics)[:10])}"
            return ""

    async def store_reflection(self, reflection: str):
        """Store reflection as a high-importance tier 3 anchor."""
        embedding = self.embeddings.encode_one(reflection)

        # Extract entities from the reflection
        entities = []
        for word in reflection.split():
            if word and word[0].isupper() and len(word) > 2:
                entities.append(word.rstrip(".,!?;:"))

        await self.store.add_anchor(
            summary=f"[Reflection] {reflection}",
            entities=list(set(entities)),
            embedding=embedding,
            source_entry_ids=[],
            importance=self.importance,
        )
