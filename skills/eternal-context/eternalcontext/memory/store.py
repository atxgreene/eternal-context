"""SQLite-backed 3-tier memory store. WAL mode, async via aiosqlite."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiosqlite
import numpy as np

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS memory_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tier INTEGER NOT NULL DEFAULT 1,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    compressed_content TEXT,
    importance REAL NOT NULL DEFAULT 0.5,
    recency REAL NOT NULL DEFAULT 1.0,
    uniqueness REAL NOT NULL DEFAULT 0.5,
    token_count INTEGER NOT NULL DEFAULT 0,
    access_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    session_id TEXT,
    metadata TEXT
);

CREATE TABLE IF NOT EXISTS embeddings (
    entry_id INTEGER PRIMARY KEY REFERENCES memory_entries(id) ON DELETE CASCADE,
    vector BLOB NOT NULL,
    model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2'
);

CREATE TABLE IF NOT EXISTS memory_anchors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    summary TEXT NOT NULL,
    entity_list TEXT,
    source_entry_ids TEXT,
    importance REAL NOT NULL DEFAULT 0.5,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    access_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS anchor_embeddings (
    anchor_id INTEGER PRIMARY KEY REFERENCES memory_anchors(id) ON DELETE CASCADE,
    vector BLOB NOT NULL,
    model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2'
);

CREATE TABLE IF NOT EXISTS keyword_index (
    word TEXT NOT NULL,
    entry_id INTEGER NOT NULL REFERENCES memory_entries(id) ON DELETE CASCADE,
    frequency INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (word, entry_id)
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    ended_at TEXT,
    summary TEXT,
    entry_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS quality_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    retrieval_precision REAL,
    compression_fidelity REAL,
    latency_ms REAL,
    measured_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sdi_weights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    importance_weight REAL NOT NULL DEFAULT 0.4,
    recency_weight REAL NOT NULL DEFAULT 0.2,
    uniqueness_weight REAL NOT NULL DEFAULT 0.2,
    relevance_weight REAL NOT NULL DEFAULT 0.2,
    feedback_score REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_entries_tier ON memory_entries(tier);
CREATE INDEX IF NOT EXISTS idx_entries_importance ON memory_entries(importance DESC);
CREATE INDEX IF NOT EXISTS idx_entries_created ON memory_entries(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_entries_session ON memory_entries(session_id);
CREATE INDEX IF NOT EXISTS idx_keyword_word ON keyword_index(word);
CREATE INDEX IF NOT EXISTS idx_anchors_importance ON memory_anchors(importance DESC);
"""


@dataclass
class MemoryEntry:
    id: int
    tier: int
    role: str
    content: str
    importance: float
    recency: float
    uniqueness: float
    token_count: int
    created_at: str
    embedding: Optional[np.ndarray] = None
    compressed_content: Optional[str] = None
    access_count: int = 0
    session_id: Optional[str] = None
    metadata: Optional[dict] = None


@dataclass
class MemoryAnchor:
    id: int
    summary: str
    entities: list[str]
    importance: float
    created_at: str
    embedding: Optional[np.ndarray] = None
    source_entry_ids: list[int] = field(default_factory=list)
    access_count: int = 0


@dataclass
class MemoryStats:
    tier1_entries: int = 0
    tier2_entries: int = 0
    tier3_anchors: int = 0
    tier1_tokens: int = 0
    tier2_tokens: int = 0
    total_entries: int = 0
    sessions: int = 0

    def __str__(self) -> str:
        return (
            f"Memory Stats:\n"
            f"  Tier 1 (Working):    {self.tier1_entries} entries, ~{self.tier1_tokens} tokens\n"
            f"  Tier 2 (Short-term): {self.tier2_entries} entries, ~{self.tier2_tokens} tokens\n"
            f"  Tier 3 (Long-term):  {self.tier3_anchors} anchors\n"
            f"  Total entries:       {self.total_entries}\n"
            f"  Sessions:            {self.sessions}"
        )


class MemoryStore:
    """SQLite-backed persistent memory store with 3-tier hierarchy."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self):
        """Open database, create schema, and run migrations."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.db_path)
        self._db.row_factory = aiosqlite.Row
        await self._db.executescript(SCHEMA_SQL)
        await self._db.commit()
        # Run incremental migrations
        from .migrations import MigrationManager
        migrator = MigrationManager(self._db)
        await migrator.migrate()

    async def close(self):
        """Close the database connection."""
        if self._db:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("MemoryStore not initialized. Call initialize() first.")
        return self._db

    # --- Entry CRUD ---

    async def add_entry(
        self,
        content: str,
        role: str,
        importance: float,
        embedding: np.ndarray,
        token_count: int,
        session_id: Optional[str] = None,
        tier: int = 1,
        metadata: Optional[dict] = None,
    ) -> int:
        """Add a memory entry with its embedding. Returns the entry ID."""
        from .embeddings import EmbeddingEngine

        cursor = await self.db.execute(
            """INSERT INTO memory_entries
               (tier, role, content, importance, token_count, session_id, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (tier, role, content, importance, token_count, session_id,
             json.dumps(metadata) if metadata else None),
        )
        entry_id = cursor.lastrowid
        await self.db.execute(
            "INSERT INTO embeddings (entry_id, vector) VALUES (?, ?)",
            (entry_id, EmbeddingEngine.to_blob(embedding)),
        )
        # Update keyword index
        await self._index_keywords(entry_id, content)
        await self.db.commit()
        return entry_id

    async def _index_keywords(self, entry_id: int, content: str):
        """Index keywords from content for fast retrieval."""
        words = set()
        for word in content.lower().split():
            cleaned = "".join(c for c in word if c.isalnum())
            if cleaned and len(cleaned) > 2:
                words.add(cleaned)
        for word in words:
            await self.db.execute(
                """INSERT INTO keyword_index (word, entry_id, frequency)
                   VALUES (?, ?, 1)
                   ON CONFLICT(word, entry_id) DO UPDATE SET frequency = frequency + 1""",
                (word, entry_id),
            )

    async def get_entries(
        self,
        tier: Optional[int] = None,
        limit: int = 50,
        min_importance: float = 0.0,
    ) -> list[MemoryEntry]:
        """Get entries, optionally filtered by tier."""
        from .embeddings import EmbeddingEngine

        if tier is not None:
            rows = await self.db.execute_fetchall(
                """SELECT e.*, emb.vector FROM memory_entries e
                   LEFT JOIN embeddings emb ON e.id = emb.entry_id
                   WHERE e.tier = ? AND e.importance >= ?
                   ORDER BY e.created_at DESC LIMIT ?""",
                (tier, min_importance, limit),
            )
        else:
            rows = await self.db.execute_fetchall(
                """SELECT e.*, emb.vector FROM memory_entries e
                   LEFT JOIN embeddings emb ON e.id = emb.entry_id
                   WHERE e.importance >= ?
                   ORDER BY e.created_at DESC LIMIT ?""",
                (min_importance, limit),
            )
        return [self._row_to_entry(r) for r in rows]

    async def get_recent_entries(self, limit: int = 10) -> list[MemoryEntry]:
        """Get the most recent tier 1 entries."""
        return await self.get_entries(tier=1, limit=limit)

    async def search_by_keywords(self, keywords: list[str], limit: int = 10) -> list[MemoryEntry]:
        """Search entries by keyword index."""
        from .embeddings import EmbeddingEngine

        if not keywords:
            return []
        placeholders = ",".join("?" * len(keywords))
        cleaned = ["".join(c for c in w.lower() if c.isalnum()) for w in keywords]
        cleaned = [w for w in cleaned if len(w) > 2]
        if not cleaned:
            return []
        placeholders = ",".join("?" * len(cleaned))
        rows = await self.db.execute_fetchall(
            f"""SELECT e.*, emb.vector, SUM(ki.frequency) as relevance
                FROM keyword_index ki
                JOIN memory_entries e ON ki.entry_id = e.id
                LEFT JOIN embeddings emb ON e.id = emb.entry_id
                WHERE ki.word IN ({placeholders})
                GROUP BY e.id
                ORDER BY relevance DESC
                LIMIT ?""",
            (*cleaned, limit),
        )
        return [self._row_to_entry(r) for r in rows]

    async def get_all_embeddings(self, tier: Optional[int] = None) -> list[tuple[int, np.ndarray]]:
        """Get all (entry_id, vector) pairs for a tier. For cosine search."""
        from .embeddings import EmbeddingEngine

        if tier is not None:
            rows = await self.db.execute_fetchall(
                """SELECT emb.entry_id, emb.vector FROM embeddings emb
                   JOIN memory_entries e ON emb.entry_id = e.id
                   WHERE e.tier = ?""",
                (tier,),
            )
        else:
            rows = await self.db.execute_fetchall(
                "SELECT entry_id, vector FROM embeddings"
            )
        return [(r[0], EmbeddingEngine.from_blob(r[1])) for r in rows]

    async def get_entry_by_id(self, entry_id: int) -> Optional[MemoryEntry]:
        """Get a single entry by ID."""
        rows = await self.db.execute_fetchall(
            """SELECT e.*, emb.vector FROM memory_entries e
               LEFT JOIN embeddings emb ON e.id = emb.entry_id
               WHERE e.id = ?""",
            (entry_id,),
        )
        if not rows:
            return None
        return self._row_to_entry(rows[0])

    async def update_entry_tier(self, entry_id: int, new_tier: int, compressed_content: Optional[str] = None):
        """Promote an entry to a higher tier."""
        await self.db.execute(
            """UPDATE memory_entries
               SET tier = ?, compressed_content = ?, updated_at = datetime('now')
               WHERE id = ?""",
            (new_tier, compressed_content, entry_id),
        )
        await self.db.commit()

    async def delete_entries(self, entry_ids: list[int]):
        """Delete entries by ID (cascades to embeddings and keyword_index)."""
        if not entry_ids:
            return
        placeholders = ",".join("?" * len(entry_ids))
        await self.db.execute(
            f"DELETE FROM memory_entries WHERE id IN ({placeholders})", entry_ids
        )
        await self.db.commit()

    async def increment_access(self, entry_ids: list[int]):
        """Increment access count for retrieved entries."""
        for eid in entry_ids:
            await self.db.execute(
                "UPDATE memory_entries SET access_count = access_count + 1 WHERE id = ?",
                (eid,),
            )
        await self.db.commit()

    # --- Session Continuity (Phase 1) ---

    async def get_recent_sessions(self, limit: int = 5) -> list[dict]:
        """Get last N sessions with summaries for wake-up context."""
        rows = await self.db.execute_fetchall(
            """SELECT id, started_at, ended_at, summary, entry_count
               FROM sessions WHERE summary IS NOT NULL
               ORDER BY started_at DESC LIMIT ?""",
            (limit,),
        )
        return [
            {"id": r[0], "started_at": r[1], "ended_at": r[2],
             "summary": r[3], "entry_count": r[4]}
            for r in rows
        ]

    async def get_session_entries(self, session_id: str, limit: int = 50) -> list[MemoryEntry]:
        """Get entries for a specific session."""
        from .embeddings import EmbeddingEngine
        rows = await self.db.execute_fetchall(
            """SELECT e.*, emb.vector FROM memory_entries e
               LEFT JOIN embeddings emb ON e.id = emb.entry_id
               WHERE e.session_id = ?
               ORDER BY e.created_at ASC LIMIT ?""",
            (session_id, limit),
        )
        return [self._row_to_entry(r) for r in rows]

    async def apply_recency_decay(self, lambda_: float = 0.001):
        """Apply exponential decay to recency field based on age."""
        await self.db.execute(
            """UPDATE memory_entries
               SET recency = MAX(0.01, recency * EXP(
                   -? * (julianday('now') - julianday(created_at)) * 86400
               ))
               WHERE tier IN (1, 2)""",
            (lambda_,),
        )
        await self.db.commit()

    # --- Importance Adjustment (Phase 2) ---

    async def adjust_importance(self, entry_ids: list[int], delta: float):
        """Adjust importance by delta, clamped to [0.0, 1.0]."""
        if not entry_ids:
            return
        for eid in entry_ids:
            await self.db.execute(
                """UPDATE memory_entries
                   SET importance = MIN(1.0, MAX(0.0, importance + ?))
                   WHERE id = ?""",
                (delta, eid),
            )
        await self.db.commit()

    # --- Anchors ---

    async def add_anchor(
        self,
        summary: str,
        entities: list[str],
        embedding: np.ndarray,
        source_entry_ids: list[int],
        importance: float = 0.5,
    ) -> int:
        """Add a tier 3 semantic anchor."""
        from .embeddings import EmbeddingEngine

        cursor = await self.db.execute(
            """INSERT INTO memory_anchors (summary, entity_list, source_entry_ids, importance)
               VALUES (?, ?, ?, ?)""",
            (summary, json.dumps(entities), json.dumps(source_entry_ids), importance),
        )
        anchor_id = cursor.lastrowid
        await self.db.execute(
            "INSERT INTO anchor_embeddings (anchor_id, vector) VALUES (?, ?)",
            (anchor_id, EmbeddingEngine.to_blob(embedding)),
        )
        await self.db.commit()
        return anchor_id

    async def get_anchors(self, limit: int = 100) -> list[MemoryAnchor]:
        """Get tier 3 anchors ordered by importance."""
        from .embeddings import EmbeddingEngine

        rows = await self.db.execute_fetchall(
            """SELECT a.*, ae.vector FROM memory_anchors a
               LEFT JOIN anchor_embeddings ae ON a.id = ae.anchor_id
               ORDER BY a.importance DESC LIMIT ?""",
            (limit,),
        )
        return [self._row_to_anchor(r) for r in rows]

    async def get_all_anchor_embeddings(self) -> list[tuple[int, np.ndarray]]:
        """Get all (anchor_id, vector) pairs for semantic search."""
        from .embeddings import EmbeddingEngine

        rows = await self.db.execute_fetchall(
            "SELECT anchor_id, vector FROM anchor_embeddings"
        )
        return [(r[0], EmbeddingEngine.from_blob(r[1])) for r in rows]

    # --- Sessions ---

    async def create_session(self, session_id: str):
        """Create a new conversation session."""
        await self.db.execute(
            "INSERT OR IGNORE INTO sessions (id) VALUES (?)", (session_id,)
        )
        await self.db.commit()

    async def end_session(self, session_id: str, summary: Optional[str] = None):
        """Mark a session as ended."""
        count_row = await self.db.execute_fetchall(
            "SELECT COUNT(*) FROM memory_entries WHERE session_id = ?",
            (session_id,),
        )
        count = count_row[0][0] if count_row else 0
        await self.db.execute(
            """UPDATE sessions
               SET ended_at = datetime('now'), summary = ?, entry_count = ?
               WHERE id = ?""",
            (summary, count, session_id),
        )
        await self.db.commit()

    # --- Quality Metrics ---

    async def log_quality(self, precision: float, fidelity: float, latency_ms: float):
        """Log a quality metric observation."""
        await self.db.execute(
            """INSERT INTO quality_metrics (retrieval_precision, compression_fidelity, latency_ms)
               VALUES (?, ?, ?)""",
            (precision, fidelity, latency_ms),
        )
        await self.db.commit()

    async def get_quality_averages(self, window: int = 100) -> dict:
        """Get rolling quality averages."""
        rows = await self.db.execute_fetchall(
            """SELECT
                 AVG(retrieval_precision) as avg_precision,
                 AVG(compression_fidelity) as avg_fidelity,
                 AVG(latency_ms) as avg_latency
               FROM (SELECT * FROM quality_metrics ORDER BY id DESC LIMIT ?)""",
            (window,),
        )
        if not rows or rows[0][0] is None:
            return {"precision": 0.0, "fidelity": 0.0, "latency_ms": 0.0}
        return {
            "precision": rows[0][0] or 0.0,
            "fidelity": rows[0][1] or 0.0,
            "latency_ms": rows[0][2] or 0.0,
        }

    # --- Stats ---

    async def get_stats(self) -> MemoryStats:
        """Get memory tier statistics."""
        stats = MemoryStats()
        for tier in (1, 2):
            rows = await self.db.execute_fetchall(
                "SELECT COUNT(*), COALESCE(SUM(token_count), 0) FROM memory_entries WHERE tier = ?",
                (tier,),
            )
            count, tokens = rows[0] if rows else (0, 0)
            if tier == 1:
                stats.tier1_entries = count
                stats.tier1_tokens = tokens
            else:
                stats.tier2_entries = count
                stats.tier2_tokens = tokens

        anchor_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) FROM memory_anchors"
        )
        stats.tier3_anchors = anchor_rows[0][0] if anchor_rows else 0

        total_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) FROM memory_entries"
        )
        stats.total_entries = total_rows[0][0] if total_rows else 0

        session_rows = await self.db.execute_fetchall(
            "SELECT COUNT(*) FROM sessions"
        )
        stats.sessions = session_rows[0][0] if session_rows else 0

        return stats

    async def get_tier1_token_count(self) -> int:
        """Get total token count in tier 1."""
        rows = await self.db.execute_fetchall(
            "SELECT COALESCE(SUM(token_count), 0) FROM memory_entries WHERE tier = 1"
        )
        return rows[0][0] if rows else 0

    # --- Helpers ---

    def _row_to_entry(self, row) -> MemoryEntry:
        from .embeddings import EmbeddingEngine

        vector_col = None
        # Row can be tuple or Row object
        if isinstance(row, dict) or hasattr(row, "keys"):
            vector_col = row.get("vector") if hasattr(row, "get") else None
            return MemoryEntry(
                id=row["id"],
                tier=row["tier"],
                role=row["role"],
                content=row["content"],
                importance=row["importance"],
                recency=row["recency"],
                uniqueness=row["uniqueness"],
                token_count=row["token_count"],
                created_at=row["created_at"],
                compressed_content=row["compressed_content"],
                access_count=row["access_count"],
                session_id=row["session_id"],
                embedding=EmbeddingEngine.from_blob(vector_col) if vector_col else None,
                metadata=json.loads(row["metadata"]) if row["metadata"] else None,
            )
        # Tuple fallback — columns match SELECT e.*, emb.vector order
        cols = [
            "id", "tier", "role", "content", "compressed_content",
            "importance", "recency", "uniqueness", "token_count", "access_count",
            "created_at", "updated_at", "session_id", "metadata", "vector",
        ]
        d = {}
        for i, name in enumerate(cols):
            if i < len(row):
                d[name] = row[i]
        return MemoryEntry(
            id=d.get("id", 0),
            tier=d.get("tier", 1),
            role=d.get("role", ""),
            content=d.get("content", ""),
            importance=d.get("importance", 0.5),
            recency=d.get("recency", 1.0),
            uniqueness=d.get("uniqueness", 0.5),
            token_count=d.get("token_count", 0),
            created_at=d.get("created_at", ""),
            compressed_content=d.get("compressed_content"),
            access_count=d.get("access_count", 0),
            session_id=d.get("session_id"),
            embedding=EmbeddingEngine.from_blob(d["vector"]) if d.get("vector") else None,
            metadata=json.loads(d["metadata"]) if d.get("metadata") else None,
        )

    def _row_to_anchor(self, row) -> MemoryAnchor:
        from .embeddings import EmbeddingEngine

        if isinstance(row, dict) or hasattr(row, "keys"):
            vector_col = row.get("vector") if hasattr(row, "get") else None
            return MemoryAnchor(
                id=row["id"],
                summary=row["summary"],
                entities=json.loads(row["entity_list"]) if row["entity_list"] else [],
                importance=row["importance"],
                created_at=row["created_at"],
                source_entry_ids=json.loads(row["source_entry_ids"]) if row["source_entry_ids"] else [],
                access_count=row["access_count"],
                embedding=EmbeddingEngine.from_blob(vector_col) if vector_col else None,
            )
        # Tuple fallback
        cols = [
            "id", "summary", "entity_list", "source_entry_ids",
            "importance", "created_at", "access_count", "vector",
        ]
        d = {}
        for i, name in enumerate(cols):
            if i < len(row):
                d[name] = row[i]
        return MemoryAnchor(
            id=d.get("id", 0),
            summary=d.get("summary", ""),
            entities=json.loads(d["entity_list"]) if d.get("entity_list") else [],
            importance=d.get("importance", 0.5),
            created_at=d.get("created_at", ""),
            source_entry_ids=json.loads(d["source_entry_ids"]) if d.get("source_entry_ids") else [],
            access_count=d.get("access_count", 0),
            embedding=EmbeddingEngine.from_blob(d["vector"]) if d.get("vector") else None,
        )
