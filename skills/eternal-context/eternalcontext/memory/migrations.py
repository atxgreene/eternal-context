"""Incremental SQLite schema migrations for Mnemosyne."""

from __future__ import annotations

import logging
from typing import Optional

import aiosqlite

logger = logging.getLogger("mnemosyne.migrations")

# (version, name, sql)
MIGRATIONS: list[tuple[int, str, str]] = [
    (1, "add_memory_type_and_confidence", """
        ALTER TABLE memory_entries ADD COLUMN memory_type TEXT DEFAULT 'conversational';
        ALTER TABLE memory_entries ADD COLUMN confidence REAL DEFAULT 1.0;
    """),
    (2, "add_merged_from", """
        ALTER TABLE memory_entries ADD COLUMN merged_from TEXT;
    """),
    (3, "add_heartbeat_and_last_accessed", """
        CREATE TABLE IF NOT EXISTS heartbeat_tasks (
            id TEXT PRIMARY KEY,
            description TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'running',
            context_snapshot TEXT,
            progress REAL DEFAULT 0.0,
            checkpoint_data TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
    """),
    (4, "add_multimodal_and_sharing", """
        ALTER TABLE memory_entries ADD COLUMN modality TEXT DEFAULT 'text';
        ALTER TABLE memory_entries ADD COLUMN file_path TEXT;
        ALTER TABLE memory_entries ADD COLUMN last_accessed_at TEXT DEFAULT (datetime('now'));
        CREATE TABLE IF NOT EXISTS clip_embeddings (
            entry_id INTEGER PRIMARY KEY REFERENCES memory_entries(id) ON DELETE CASCADE,
            vector BLOB NOT NULL,
            model TEXT NOT NULL DEFAULT 'clip-vit-base-patch32'
        );
    """),
]

MIGRATION_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class MigrationManager:
    """Manages incremental SQLite schema migrations."""

    def __init__(self, db: aiosqlite.Connection):
        self.db = db

    async def initialize(self):
        """Create the migrations tracking table."""
        await self.db.execute(MIGRATION_TABLE_SQL)
        await self.db.commit()

    async def get_current_version(self) -> int:
        """Get the highest applied migration version."""
        try:
            rows = await self.db.execute_fetchall(
                "SELECT MAX(version) FROM schema_migrations"
            )
            return rows[0][0] or 0
        except Exception:
            return 0

    async def migrate(self):
        """Apply all pending migrations."""
        await self.initialize()
        current = await self.get_current_version()

        for version, name, sql in MIGRATIONS:
            if version <= current:
                continue
            await self._apply_migration(version, name, sql)

        new_version = await self.get_current_version()
        if new_version > current:
            logger.info(f"Migrated schema from v{current} to v{new_version}")

    async def _apply_migration(self, version: int, name: str, sql: str):
        """Apply a single migration."""
        logger.info(f"Applying migration {version}: {name}")
        # Execute each statement separately (ALTER TABLE can't be batched in SQLite)
        for statement in sql.strip().split(";"):
            statement = statement.strip()
            if not statement:
                continue
            try:
                await self.db.execute(statement)
            except Exception as e:
                # Column already exists or table already exists — safe to skip
                if "duplicate column" in str(e).lower() or "already exists" in str(e).lower():
                    logger.debug(f"Skipping (already applied): {e}")
                else:
                    raise

        await self.db.execute(
            "INSERT INTO schema_migrations (version, name) VALUES (?, ?)",
            (version, name),
        )
        await self.db.commit()
