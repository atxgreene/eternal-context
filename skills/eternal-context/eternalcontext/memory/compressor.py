"""TurboQuant-inspired block compression for tier promotion."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .embeddings import EmbeddingEngine
from .store import MemoryEntry

logger = logging.getLogger("eternalcontext.compressor")

BLOCK_SIZE = 8  # Tokens per compression block (from TurboQuant research)
MIN_BLOCK_SIZE = 4


@dataclass
class CompressedBlock:
    source_ids: list[int]
    compressed_text: str
    embedding: np.ndarray
    importance: float  # Max importance from block
    token_count: int  # Compressed token count


class TurboQuantCompressor:
    """Block-wise compression inspired by TurboQuant research.

    Groups entries into blocks of 8, applies:
    - Mean pooling on embeddings
    - Max pooling on importance
    - Key phrase extraction for text
    """

    def __init__(self, target_ratio: float = 7.6):
        self.target_ratio = target_ratio
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def compress(self, entries: list[MemoryEntry]) -> list[CompressedBlock]:
        """Compress a list of memory entries into blocks."""
        if not entries:
            return []

        blocks = []
        for i in range(0, len(entries), BLOCK_SIZE):
            block_entries = entries[i : i + BLOCK_SIZE]
            if len(block_entries) < MIN_BLOCK_SIZE:
                # Too small to compress — merge with previous if possible
                if blocks:
                    # Extend the last block's text
                    for entry in block_entries:
                        blocks[-1].compressed_text += f" | {self._extract_key_phrases(entry.content)}"
                    continue
                # Otherwise just process as-is
            compressed = self._compress_block(block_entries)
            blocks.append(compressed)

        return blocks

    def adaptive_compress(self, entries: list[MemoryEntry]) -> list[CompressedBlock]:
        """Compress with importance-aware ratios.

        High importance entries get gentler compression.
        """
        if not entries:
            return []

        # Sort by importance to group similar-importance entries
        sorted_entries = sorted(entries, key=lambda e: e.importance, reverse=True)

        # Split into importance tiers
        high = [e for e in sorted_entries if e.importance > 0.8]
        medium = [e for e in sorted_entries if 0.5 <= e.importance <= 0.8]
        low = [e for e in sorted_entries if e.importance < 0.5]

        blocks = []

        # High importance: smaller blocks (2-4), less compression
        for i in range(0, len(high), 4):
            chunk = high[i : i + 4]
            if chunk:
                blocks.append(self._compress_block(chunk))

        # Medium importance: standard blocks (8)
        for i in range(0, len(medium), BLOCK_SIZE):
            chunk = medium[i : i + BLOCK_SIZE]
            if len(chunk) >= MIN_BLOCK_SIZE:
                blocks.append(self._compress_block(chunk))

        # Low importance: larger blocks (12-16), more aggressive
        for i in range(0, len(low), 16):
            chunk = low[i : i + 16]
            if chunk:
                blocks.append(self._compress_block(chunk))

        return blocks

    def _compress_block(self, entries: list[MemoryEntry]) -> CompressedBlock:
        """Compress a block of entries into a single CompressedBlock."""
        source_ids = [e.id for e in entries]

        # Embedding: mean pooling
        embeddings = [e.embedding for e in entries if e.embedding is not None]
        if embeddings:
            stacked = np.stack(embeddings)
            mean_embedding = np.mean(stacked, axis=0).astype(np.float32)
        else:
            mean_embedding = np.zeros(384, dtype=np.float32)

        # Importance: max pooling
        max_importance = max(e.importance for e in entries)

        # Text: extract key phrases from each entry
        phrases = []
        for entry in entries:
            phrase = self._extract_key_phrases(entry.content)
            if phrase:
                phrases.append(phrase)
        compressed_text = " | ".join(phrases)

        # Token count
        input_tokens = sum(e.token_count for e in entries)
        output_tokens = max(1, len(compressed_text) // 4)

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        return CompressedBlock(
            source_ids=source_ids,
            compressed_text=compressed_text,
            embedding=mean_embedding,
            importance=max_importance,
            token_count=output_tokens,
        )

    def _extract_key_phrases(self, text: str, max_words: int = 15) -> str:
        """Extract the most important phrases from text."""
        if not text:
            return ""

        words = text.split()
        if len(words) <= max_words:
            return text

        # Score each word
        scored = []
        for i, word in enumerate(words):
            score = 0.5
            if word[0:1].isupper():
                score += 0.3  # Proper nouns / sentence starts
            if any(c in word for c in "?!:"):
                score += 0.2  # Punctuation signals importance
            if len(word) > 6:
                score += 0.1  # Longer words tend to carry more meaning
            # Position bias: first and last words matter more
            if i < 3 or i > len(words) - 3:
                score += 0.15
            scored.append((score, word))

        # Keep top max_words by score
        scored.sort(key=lambda x: x[0], reverse=True)
        kept = scored[:max_words]
        # Restore original order
        kept_words = {w for _, w in kept}
        return " ".join(w for w in words if w in kept_words)

    @property
    def compression_ratio(self) -> float:
        if self.total_output_tokens == 0:
            return 0.0
        return self.total_input_tokens / self.total_output_tokens

    def get_stats(self) -> dict:
        return {
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "compression_ratio": self.compression_ratio,
        }
