"""Multi-user memory isolation -- each user gets their own memory context."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from .memory.store import MemoryStore

logger = logging.getLogger("mnemosyne.users")

USER_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    channel TEXT NOT NULL DEFAULT 'cli',
    display_name TEXT,
    first_seen TEXT NOT NULL DEFAULT (datetime('now')),
    last_seen TEXT NOT NULL DEFAULT (datetime('now')),
    interaction_count INTEGER NOT NULL DEFAULT 0,
    preferences TEXT,
    metadata TEXT
);
"""


@dataclass
class UserContext:
    """Per-user context that persists across sessions."""
    user_id: str
    channel: str = "cli"
    display_name: str = ""
    interaction_count: int = 0
    preferences: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


class UserManager:
    """Manages per-user profiles and memory isolation.

    Each user's memory entries are tagged with their user_id via session_id.
    This allows retrieval scoped to a specific user.
    """

    def __init__(self, store: MemoryStore):
        self.store = store
        self._cache: dict[str, UserContext] = {}

    async def initialize(self):
        """Create user profiles table."""
        await self.store.db.executescript(USER_SCHEMA)
        await self.store.db.commit()

    async def get_or_create(
        self, user_id: str, channel: str = "cli", display_name: str = ""
    ) -> UserContext:
        """Get existing user context or create a new one."""
        if user_id in self._cache:
            ctx = self._cache[user_id]
            ctx.interaction_count += 1
            return ctx

        # Check database
        rows = await self.store.db.execute_fetchall(
            "SELECT * FROM user_profiles WHERE user_id = ?", (user_id,)
        )

        if rows:
            row = rows[0]
            ctx = UserContext(
                user_id=row[0],
                channel=row[1],
                display_name=row[2] or "",
                interaction_count=row[4] + 1,
                preferences=json.loads(row[5]) if row[5] else {},
                metadata=json.loads(row[6]) if row[6] else {},
            )
        else:
            ctx = UserContext(
                user_id=user_id,
                channel=channel,
                display_name=display_name,
                interaction_count=1,
            )
            await self.store.db.execute(
                """INSERT INTO user_profiles (user_id, channel, display_name)
                   VALUES (?, ?, ?)""",
                (user_id, channel, display_name),
            )
            await self.store.db.commit()
            logger.info(f"New user: {user_id} ({display_name or 'unnamed'}) via {channel}")

        self._cache[user_id] = ctx
        return ctx

    async def update(self, ctx: UserContext):
        """Persist user context changes."""
        await self.store.db.execute(
            """UPDATE user_profiles
               SET display_name = ?, last_seen = datetime('now'),
                   interaction_count = ?, preferences = ?, metadata = ?
               WHERE user_id = ?""",
            (ctx.display_name, ctx.interaction_count,
             json.dumps(ctx.preferences), json.dumps(ctx.metadata),
             ctx.user_id),
        )
        await self.store.db.commit()

    async def get_all_users(self, limit: int = 100) -> list[UserContext]:
        """Get all known users."""
        rows = await self.store.db.execute_fetchall(
            "SELECT * FROM user_profiles ORDER BY last_seen DESC LIMIT ?",
            (limit,),
        )
        return [
            UserContext(
                user_id=r[0], channel=r[1], display_name=r[2] or "",
                interaction_count=r[4],
                preferences=json.loads(r[5]) if r[5] else {},
                metadata=json.loads(r[6]) if r[6] else {},
            )
            for r in rows
        ]

    async def get_user_stats(self) -> dict:
        """Get aggregate user statistics."""
        rows = await self.store.db.execute_fetchall(
            "SELECT COUNT(*), SUM(interaction_count) FROM user_profiles"
        )
        total_users = rows[0][0] if rows else 0
        total_interactions = rows[0][1] if rows else 0

        channel_rows = await self.store.db.execute_fetchall(
            "SELECT channel, COUNT(*) FROM user_profiles GROUP BY channel"
        )
        by_channel = {r[0]: r[1] for r in channel_rows}

        return {
            "total_users": total_users,
            "total_interactions": total_interactions or 0,
            "by_channel": by_channel,
        }
