"""Heartbeat Manager — persistent task resumption across sessions."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from uuid import uuid4

from .memory.store import MemoryStore

logger = logging.getLogger("mnemosyne.heartbeat")


@dataclass
class HeartbeatState:
    task_id: str
    description: str
    status: str  # "running", "paused", "completed", "failed"
    progress: float = 0.0
    context_snapshot: Optional[dict] = None
    checkpoint_data: Optional[dict] = None
    created_at: str = ""
    updated_at: str = ""


class HeartbeatManager:
    """Stores execution state for long tasks. Tasks survive session boundaries."""

    def __init__(self, store: MemoryStore):
        self.store = store

    async def create_task(self, description: str, context: Optional[dict] = None) -> str:
        """Create a new persistent task. Returns task_id."""
        task_id = str(uuid4())[:8]
        await self.store.db.execute(
            """INSERT INTO heartbeat_tasks (id, description, status, context_snapshot)
               VALUES (?, ?, 'running', ?)""",
            (task_id, description, json.dumps(context) if context else None),
        )
        await self.store.db.commit()
        logger.info(f"Created task {task_id}: {description}")
        return task_id

    async def checkpoint(self, task_id: str, progress: float, data: Optional[dict] = None):
        """Save a checkpoint for a running task."""
        await self.store.db.execute(
            """UPDATE heartbeat_tasks
               SET progress = ?, checkpoint_data = ?, updated_at = datetime('now')
               WHERE id = ?""",
            (progress, json.dumps(data) if data else None, task_id),
        )
        await self.store.db.commit()

    async def pause(self, task_id: str):
        """Pause a task, saving current state."""
        await self.store.db.execute(
            """UPDATE heartbeat_tasks
               SET status = 'paused', updated_at = datetime('now')
               WHERE id = ?""",
            (task_id,),
        )
        await self.store.db.commit()
        logger.info(f"Paused task {task_id}")

    async def resume(self, task_id: str) -> Optional[HeartbeatState]:
        """Resume a paused task, restoring context."""
        rows = await self.store.db.execute_fetchall(
            "SELECT * FROM heartbeat_tasks WHERE id = ?", (task_id,)
        )
        if not rows:
            return None

        row = rows[0]
        await self.store.db.execute(
            """UPDATE heartbeat_tasks
               SET status = 'running', updated_at = datetime('now')
               WHERE id = ?""",
            (task_id,),
        )
        await self.store.db.commit()

        return HeartbeatState(
            task_id=row[0],
            description=row[1],
            status="running",
            progress=row[4] or 0.0,
            context_snapshot=json.loads(row[3]) if row[3] else None,
            checkpoint_data=json.loads(row[5]) if row[5] else None,
            created_at=row[6] or "",
            updated_at=row[7] or "",
        )

    async def complete(self, task_id: str):
        """Mark a task as completed."""
        await self.store.db.execute(
            """UPDATE heartbeat_tasks
               SET status = 'completed', progress = 1.0, updated_at = datetime('now')
               WHERE id = ?""",
            (task_id,),
        )
        await self.store.db.commit()

    async def get_pending_tasks(self) -> list[HeartbeatState]:
        """Get all paused/running tasks from previous sessions."""
        rows = await self.store.db.execute_fetchall(
            "SELECT * FROM heartbeat_tasks WHERE status IN ('running', 'paused') ORDER BY created_at DESC"
        )
        tasks = []
        for row in rows:
            tasks.append(HeartbeatState(
                task_id=row[0],
                description=row[1],
                status=row[2],
                progress=row[4] or 0.0,
                context_snapshot=json.loads(row[3]) if row[3] else None,
                checkpoint_data=json.loads(row[5]) if row[5] else None,
                created_at=row[6] or "",
                updated_at=row[7] or "",
            ))
        return tasks
