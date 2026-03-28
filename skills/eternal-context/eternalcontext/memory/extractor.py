"""Memory Extractor — confidence-weighted memory extraction from dialogue."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from .embeddings import EmbeddingEngine
from .store import MemoryStore

logger = logging.getLogger("mnemosyne.extractor")

# Patterns for explicit memory statements
EXPLICIT_PATTERNS = [
    r"(?:my name is|i am|i'm)\s+(\w+)",
    r"(?:i work at|i'm at|i work for)\s+(.+?)(?:\.|,|$)",
    r"(?:remember that|note that|keep in mind)\s+(.+?)(?:\.|$)",
    r"(?:i prefer|i like|i want)\s+(.+?)(?:\.|,|$)",
    r"(?:i live in|i'm from|i'm based in)\s+(.+?)(?:\.|,|$)",
]


@dataclass
class ExtractedMemory:
    content: str
    memory_type: str  # "explicit", "pattern", "inferred"
    confidence: float  # 1.0, 0.8, 0.6
    source_turn: int


class MemoryExtractor:
    """Analyzes dialogue turns for extractable memories with confidence weights."""

    CONFIDENCE_MAP = {
        "explicit": 1.0,
        "pattern": 0.8,
        "inferred": 0.6,
    }

    def __init__(self, store: MemoryStore, embeddings: EmbeddingEngine):
        self.store = store
        self.embeddings = embeddings

    async def extract_from_turn(
        self,
        user_msg: str,
        assistant_msg: str,
        turn_number: int,
    ) -> list[ExtractedMemory]:
        """Analyze a conversation turn for extractable memories."""
        extracted = []

        # Check for explicit memory statements in user message
        for pattern in EXPLICIT_PATTERNS:
            matches = re.finditer(pattern, user_msg, re.IGNORECASE)
            for match in matches:
                content = match.group(0).strip()
                if len(content) > 5:
                    extracted.append(ExtractedMemory(
                        content=content,
                        memory_type="explicit",
                        confidence=1.0,
                        source_turn=turn_number,
                    ))

        # Check for factual statements (pattern-level confidence)
        factual_indicators = [
            r"(?:the|our|my)\s+\w+\s+is\s+(.+?)(?:\.|,|$)",
            r"(?:we decided|we agreed|the plan is)\s+(.+?)(?:\.|$)",
        ]
        for pattern in factual_indicators:
            matches = re.finditer(pattern, user_msg, re.IGNORECASE)
            for match in matches:
                content = match.group(0).strip()
                if len(content) > 10 and content not in [e.content for e in extracted]:
                    extracted.append(ExtractedMemory(
                        content=content,
                        memory_type="pattern",
                        confidence=0.8,
                        source_turn=turn_number,
                    ))

        # Store extracted memories
        if extracted:
            await self._store_extracted(extracted)
            logger.debug(f"Extracted {len(extracted)} memories from turn {turn_number}")

        return extracted

    async def _store_extracted(self, memories: list[ExtractedMemory]):
        """Store extracted memories with confidence as importance modifier."""
        for mem in memories:
            embedding = self.embeddings.encode_one(mem.content)
            importance = 0.5 + (mem.confidence * 0.4)  # Scale confidence to importance
            await self.store.add_entry(
                content=f"[{mem.memory_type}] {mem.content}",
                role="memory",
                importance=importance,
                embedding=embedding,
                token_count=len(mem.content) // 4,
                metadata={"memory_type": mem.memory_type, "confidence": mem.confidence},
            )
