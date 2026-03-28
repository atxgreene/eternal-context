"""BM25 sparse retrieval index for keyword-based memory search."""

from __future__ import annotations

import math
from collections import Counter
from typing import Optional

from .store import MemoryStore


class BM25Index:
    """In-memory BM25 index for sparse keyword retrieval alongside dense embeddings."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._documents: dict[int, list[str]] = {}  # entry_id -> tokenized words
        self._doc_lengths: dict[int, int] = {}
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0
        self._n_docs: int = 0

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenization with lowercasing and filtering."""
        return [
            w for w in text.lower().split()
            if len(w) > 2 and w.isalnum()
        ]

    def add_document(self, entry_id: int, text: str):
        """Tokenize and add a document to the index."""
        tokens = self._tokenize(text)
        self._documents[entry_id] = tokens
        self._doc_lengths[entry_id] = len(tokens)
        self._n_docs = len(self._documents)
        # Recompute IDF lazily on next query
        self._idf.clear()

    def remove_document(self, entry_id: int):
        """Remove a document from the index."""
        self._documents.pop(entry_id, None)
        self._doc_lengths.pop(entry_id, None)
        self._n_docs = len(self._documents)
        self._idf.clear()

    def _compute_idf(self):
        """Compute IDF scores for all terms."""
        if self._idf:
            return
        df: dict[str, int] = {}
        for tokens in self._documents.values():
            unique = set(tokens)
            for token in unique:
                df[token] = df.get(token, 0) + 1

        n = max(self._n_docs, 1)
        for term, freq in df.items():
            self._idf[term] = math.log((n - freq + 0.5) / (freq + 0.5) + 1.0)

        total_length = sum(self._doc_lengths.values())
        self._avgdl = total_length / max(n, 1)

    def score(self, query: str) -> dict[int, float]:
        """Score all documents against a query. Returns {entry_id: bm25_score}."""
        self._compute_idf()
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return {}

        scores: dict[int, float] = {}
        for entry_id, doc_tokens in self._documents.items():
            tf_counts = Counter(doc_tokens)
            doc_len = self._doc_lengths.get(entry_id, 1)

            doc_score = 0.0
            for qt in query_tokens:
                if qt not in self._idf:
                    continue
                tf = tf_counts.get(qt, 0)
                idf = self._idf[qt]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / max(self._avgdl, 1))
                doc_score += idf * (numerator / max(denominator, 0.001))

            if doc_score > 0:
                scores[entry_id] = doc_score

        return scores

    def score_normalized(self, query: str) -> dict[int, float]:
        """Score and normalize to [0, 1] range."""
        raw = self.score(query)
        if not raw:
            return {}
        max_score = max(raw.values())
        if max_score == 0:
            return {}
        return {k: v / max_score for k, v in raw.items()}

    async def build_from_store(self, store: MemoryStore, tier: Optional[int] = None):
        """Build the full BM25 index from all entries in the store."""
        entries = await store.get_entries(tier=tier, limit=100000)
        for entry in entries:
            self.add_document(entry.id, entry.content)
        self._compute_idf()
