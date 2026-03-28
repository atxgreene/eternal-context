"""Goal Tracker -- track user goals across sessions, proactive check-ins."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from .memory.store import MemoryStore

logger = logging.getLogger("mnemosyne.goals")

GOALS_SCHEMA = """
CREATE TABLE IF NOT EXISTS user_goals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL,
    description TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    priority TEXT NOT NULL DEFAULT 'medium',
    progress REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at TEXT,
    check_in_count INTEGER NOT NULL DEFAULT 0,
    last_check_in TEXT,
    metadata TEXT
);

CREATE INDEX IF NOT EXISTS idx_goals_user ON user_goals(user_id);
CREATE INDEX IF NOT EXISTS idx_goals_status ON user_goals(status);
"""

# Patterns that suggest goal-setting language
GOAL_PATTERNS = [
    r"(?:i want to|i need to|i'm going to|my goal is to|i plan to|i aim to)\s+(.+?)(?:\.|,|!|$)",
    r"(?:let's|we should|we need to|i have to)\s+(.+?)(?:\.|,|!|$)",
    r"(?:the goal is|the objective is|the plan is)\s+(.+?)(?:\.|,|!|$)",
    r"(?:working on|focused on|trying to)\s+(.+?)(?:\.|,|!|$)",
]

# Patterns that suggest progress
PROGRESS_PATTERNS = [
    (r"(?:finished|completed|done with|shipped)\s+(.+)", 1.0),
    (r"(?:almost done|nearly there|close to finishing)\s+(.+)", 0.8),
    (r"(?:halfway|half done|making progress on)\s+(.+)", 0.5),
    (r"(?:started|beginning|kicked off)\s+(.+)", 0.1),
    (r"(?:stuck on|blocked by|struggling with)\s+(.+)", None),  # No progress change
]


@dataclass
class Goal:
    id: int
    title: str
    status: str = "active"
    priority: str = "medium"
    progress: float = 0.0
    description: str = ""
    check_in_count: int = 0
    created_at: str = ""
    updated_at: str = ""


class GoalTracker:
    """Tracks user goals across sessions and provides proactive check-ins."""

    def __init__(self, store: MemoryStore):
        self.store = store

    async def initialize(self):
        await self.store.db.executescript(GOALS_SCHEMA)
        await self.store.db.commit()

    async def detect_goals(self, text: str, user_id: str = "default") -> list[str]:
        """Detect potential goals from user messages."""
        detected = []
        for pattern in GOAL_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                goal_text = match.group(1).strip()[:200]
                if len(goal_text) > 5:
                    detected.append(goal_text)

        # Auto-create detected goals
        for goal_text in detected:
            existing = await self.find_similar_goal(goal_text, user_id)
            if not existing:
                await self.add_goal(goal_text, user_id=user_id)
                logger.debug(f"Auto-detected goal: {goal_text[:50]}")

        return detected

    async def detect_progress(self, text: str, user_id: str = "default"):
        """Detect progress updates from user messages."""
        for pattern, progress in PROGRESS_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                topic = match.group(1).strip()[:100]
                goal = await self.find_similar_goal(topic, user_id)
                if goal:
                    if progress is not None:
                        await self.update_progress(goal.id, progress)
                    if progress == 1.0:
                        await self.complete_goal(goal.id)

    async def add_goal(
        self, title: str, description: str = "", user_id: str = "default",
        priority: str = "medium",
    ) -> int:
        cursor = await self.store.db.execute(
            """INSERT INTO user_goals (user_id, title, description, priority)
               VALUES (?, ?, ?, ?)""",
            (user_id, title, description, priority),
        )
        await self.store.db.commit()
        return cursor.lastrowid

    async def find_similar_goal(self, text: str, user_id: str) -> Optional[Goal]:
        """Find an active goal similar to the given text."""
        goals = await self.get_active_goals(user_id)
        text_words = set(text.lower().split())
        for goal in goals:
            goal_words = set(goal.title.lower().split())
            overlap = len(text_words & goal_words)
            if overlap >= 2 or (overlap >= 1 and len(text_words) <= 3):
                return goal
        return None

    async def update_progress(self, goal_id: int, progress: float):
        await self.store.db.execute(
            """UPDATE user_goals SET progress = ?, updated_at = datetime('now')
               WHERE id = ?""",
            (min(1.0, max(0.0, progress)), goal_id),
        )
        await self.store.db.commit()

    async def complete_goal(self, goal_id: int):
        await self.store.db.execute(
            """UPDATE user_goals
               SET status = 'completed', progress = 1.0,
                   completed_at = datetime('now'), updated_at = datetime('now')
               WHERE id = ?""",
            (goal_id,),
        )
        await self.store.db.commit()

    async def get_active_goals(self, user_id: str = "default") -> list[Goal]:
        rows = await self.store.db.execute_fetchall(
            """SELECT id, title, status, priority, progress, description,
                      check_in_count, created_at, updated_at
               FROM user_goals WHERE user_id = ? AND status = 'active'
               ORDER BY priority DESC, created_at DESC""",
            (user_id,),
        )
        return [Goal(
            id=r[0], title=r[1], status=r[2], priority=r[3],
            progress=r[4], description=r[5] or "", check_in_count=r[6],
            created_at=r[7], updated_at=r[8],
        ) for r in rows]

    async def get_all_goals(self, user_id: str = "default", limit: int = 20) -> list[Goal]:
        rows = await self.store.db.execute_fetchall(
            """SELECT id, title, status, priority, progress, description,
                      check_in_count, created_at, updated_at
               FROM user_goals WHERE user_id = ?
               ORDER BY status ASC, updated_at DESC LIMIT ?""",
            (user_id, limit),
        )
        return [Goal(
            id=r[0], title=r[1], status=r[2], priority=r[3],
            progress=r[4], description=r[5] or "", check_in_count=r[6],
            created_at=r[7], updated_at=r[8],
        ) for r in rows]

    async def get_check_in_prompt(self, user_id: str = "default") -> Optional[str]:
        """Generate a proactive check-in prompt about active goals."""
        goals = await self.get_active_goals(user_id)
        if not goals:
            return None

        # Find goals that haven't been checked in on recently
        stale = [g for g in goals if g.progress < 1.0]
        if not stale:
            return None

        lines = ["Active goals I'm tracking for you:"]
        for g in stale[:5]:
            bar = self._progress_bar(g.progress)
            lines.append(f"  {bar} {g.title}")
        return "\n".join(lines)

    @staticmethod
    def _progress_bar(progress: float, width: int = 10) -> str:
        filled = int(progress * width)
        bar = "#" * filled + "-" * (width - filled)
        return f"[{bar}] {progress*100:.0f}%"

    async def get_summary(self) -> str:
        all_rows = await self.store.db.execute_fetchall(
            "SELECT status, COUNT(*) FROM user_goals GROUP BY status"
        )
        status_counts = {r[0]: r[1] for r in all_rows}
        active = status_counts.get("active", 0)
        completed = status_counts.get("completed", 0)
        total = sum(status_counts.values())

        lines = [f"Goals: {active} active, {completed} completed, {total} total"]

        goals = await self.get_active_goals()
        for g in goals[:5]:
            bar = self._progress_bar(g.progress)
            lines.append(f"  {bar} {g.title}")

        return "\n".join(lines)
