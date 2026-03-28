"""Shared Memory Bus — multi-instance anchor sharing via shared SQLite."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional
from uuid import uuid4

import aiosqlite
import numpy as np

from .embeddings import EmbeddingEngine
from .store import MemoryAnchor

logger = logging.getLogger("mnemosyne.sharing")

SHARED_SCHEMA = """
CREATE TABLE IF NOT EXISTS shared_anchors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_instance TEXT NOT NULL,
    summary TEXT NOT NULL,
    entity_list TEXT,
    importance REAL NOT NULL DEFAULT 0.5,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS shared_embeddings (
    anchor_id INTEGER PRIMARY KEY REFERENCES shared_anchors(id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);
"""


class SharedMemoryBus:
    """Shared tier 3 anchor database for multi-instance knowledge transfer.

    Each Mnemosyne instance can publish high-importance anchors to a shared
    database and pull relevant anchors from other instances.
    """

    def __init__(self, shared_db_path: str, instance_id: Optional[str] = None):
        self.shared_db_path = shared_db_path
        self.instance_id = instance_id or str(uuid4())[:8]
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self):
        """Open shared database."""
        Path(self.shared_db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.shared_db_path)
        await self._db.executescript(SHARED_SCHEMA)
        await self._db.commit()
        logger.info(f"Shared memory bus connected (instance: {self.instance_id})")

    async def close(self):
        if self._db:
            await self._db.close()

    async def publish_anchor(
        self,
        summary: str,
        entities: list[str],
        embedding: np.ndarray,
        importance: float = 0.5,
    ):
        """Publish an anchor to the shared store."""
        cursor = await self._db.execute(
            """INSERT INTO shared_anchors (source_instance, summary, entity_list, importance)
               VALUES (?, ?, ?, ?)""",
            (self.instance_id, summary, json.dumps(entities), importance),
        )
        anchor_id = cursor.lastrowid
        await self._db.execute(
            "INSERT INTO shared_embeddings (anchor_id, vector) VALUES (?, ?)",
            (anchor_id, EmbeddingEngine.to_blob(embedding)),
        )
        await self._db.commit()
        logger.debug(f"Published anchor #{anchor_id} to shared bus")

    async def pull_relevant(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        exclude_self: bool = True,
    ) -> list[MemoryAnchor]:
        """Pull relevant anchors from the shared store."""
        query = "SELECT sa.*, se.vector FROM shared_anchors sa JOIN shared_embeddings se ON sa.id = se.anchor_id"
        if exclude_self:
            query += f" WHERE sa.source_instance != ?"
            rows = await self._db.execute_fetchall(query, (self.instance_id,))
        else:
            rows = await self._db.execute_fetchall(query)

        if not rows:
            return []

        # Score by cosine similarity
        results = []
        for row in rows:
            vector = EmbeddingEngine.from_blob(row[-1])
            sim = EmbeddingEngine.cosine_similarity(query_embedding, vector)
            if sim > 0.2:
                results.append((sim, MemoryAnchor(
                    id=row[0],
                    summary=row[2],
                    entities=json.loads(row[3]) if row[3] else [],
                    importance=row[4],
                    created_at=row[5],
                    embedding=vector,
                )))

        results.sort(key=lambda x: x[0], reverse=True)
        return [anchor for _, anchor in results[:k]]
