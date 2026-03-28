"""Scheduler -- periodic tasks and proactive notifications."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

logger = logging.getLogger("mnemosyne.scheduler")


@dataclass
class ScheduledTask:
    name: str
    callback: Callable  # async callable
    interval_seconds: int
    last_run: float = 0.0
    run_count: int = 0
    enabled: bool = True
    run_on_start: bool = False


class Scheduler:
    """Background task scheduler for periodic operations.

    Runs registered tasks at their configured intervals.
    Used for: memory maintenance, health checks, notifications, syncs.
    """

    def __init__(self):
        self.tasks: dict[str, ScheduledTask] = {}
        self._running = False
        self._task: Optional[asyncio.Task] = None

    def register(
        self,
        name: str,
        callback: Callable,
        interval_seconds: int,
        run_on_start: bool = False,
    ):
        """Register a periodic task."""
        self.tasks[name] = ScheduledTask(
            name=name,
            callback=callback,
            interval_seconds=interval_seconds,
            run_on_start=run_on_start,
        )

    async def start(self):
        """Start the scheduler loop."""
        self._running = True

        # Run on-start tasks
        for task in self.tasks.values():
            if task.run_on_start and task.enabled:
                await self._run_task(task)

        self._task = asyncio.create_task(self._loop())
        logger.info(f"Scheduler started with {len(self.tasks)} tasks")

    async def stop(self):
        """Stop the scheduler."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _loop(self):
        """Main scheduler loop."""
        while self._running:
            now = time.time()
            for task in self.tasks.values():
                if not task.enabled:
                    continue
                if now - task.last_run >= task.interval_seconds:
                    await self._run_task(task)
            await asyncio.sleep(5)  # Check every 5 seconds

    async def _run_task(self, task: ScheduledTask):
        """Run a single task."""
        try:
            await task.callback()
            task.last_run = time.time()
            task.run_count += 1
        except Exception as e:
            logger.error(f"Scheduler task '{task.name}' failed: {e}")

    def get_status(self) -> list[dict]:
        """Get status of all scheduled tasks."""
        return [
            {
                "name": t.name,
                "interval": f"{t.interval_seconds}s",
                "runs": t.run_count,
                "enabled": t.enabled,
                "last_run": time.strftime("%H:%M:%S", time.localtime(t.last_run)) if t.last_run else "never",
            }
            for t in self.tasks.values()
        ]
