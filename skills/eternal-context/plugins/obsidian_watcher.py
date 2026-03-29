"""Obsidian Watcher Plugin -- monitors the vault Inbox and tagged notes for changes.

Uses ``watchdog`` for filesystem monitoring and runs as a background asyncio task.
New .md files in ``Mnemosyne/Inbox/`` are auto-imported into memory.
Notes anywhere in the vault tagged with ``#mnemosyne`` are imported on change.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent

    HAS_WATCHDOG = True
except ImportError:
    HAS_WATCHDOG = False

if TYPE_CHECKING:
    from eternalcontext.agent import MnemosyneAgent
    from eternalcontext.obsidian_sync import ObsidianSync

logger = logging.getLogger("mnemosyne.obsidian_watcher")


# ---------------------------------------------------------------------------
# Watchdog event handler
# ---------------------------------------------------------------------------

if HAS_WATCHDOG:

    class _InboxHandler(FileSystemEventHandler):
        """Handles new files landing in Mnemosyne/Inbox/."""

        def __init__(self, loop: asyncio.AbstractEventLoop, sync: ObsidianSync):
            super().__init__()
            self._loop = loop
            self._sync = sync

        def on_created(self, event: FileCreatedEvent):
            if event.is_directory:
                return
            if not event.src_path.endswith(".md"):
                return
            logger.info("Inbox: new file detected -- %s", Path(event.src_path).name)
            asyncio.run_coroutine_threadsafe(
                self._sync.import_file(event.src_path), self._loop
            )

    class _TagHandler(FileSystemEventHandler):
        """Handles modifications to any .md file in the vault.

        Checks whether the file contains the configured tag and, if so,
        imports it into Mnemosyne memory.
        """

        def __init__(
            self,
            loop: asyncio.AbstractEventLoop,
            sync: ObsidianSync,
            tag: str,
            subfolder: str,
        ):
            super().__init__()
            self._loop = loop
            self._sync = sync
            self._tag = tag
            self._subfolder = subfolder

        def _should_process(self, path: str) -> bool:
            p = Path(path)
            if not p.suffix.lower() == ".md":
                return False
            # Ignore files inside the Mnemosyne subfolder
            try:
                rel = p.relative_to(self._sync.vault_path)
                if str(rel).startswith(self._subfolder):
                    return False
            except ValueError:
                pass
            # Ignore hidden directories
            if any(part.startswith(".") for part in p.parts):
                return False
            return True

        def _has_tag(self, path: str) -> bool:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read(4096)  # Only read first 4KB for tag check
                return self._tag in content
            except Exception:
                return False

        def on_modified(self, event):
            if event.is_directory:
                return
            if not self._should_process(event.src_path):
                return
            if not self._has_tag(event.src_path):
                return
            logger.info("Tagged note modified -- %s", Path(event.src_path).name)
            asyncio.run_coroutine_threadsafe(
                self._sync.import_file(event.src_path), self._loop
            )

        def on_created(self, event):
            if event.is_directory:
                return
            if not self._should_process(event.src_path):
                return
            if not self._has_tag(event.src_path):
                return
            logger.info("Tagged note created -- %s", Path(event.src_path).name)
            asyncio.run_coroutine_threadsafe(
                self._sync.import_file(event.src_path), self._loop
            )


# ---------------------------------------------------------------------------
# Plugin class
# ---------------------------------------------------------------------------

class ObsidianWatcherPlugin:
    """Background file watcher that monitors the Obsidian vault.

    Watches:
    - ``Mnemosyne/Inbox/`` for new files  (auto-import)
    - Entire vault for ``#mnemosyne``-tagged note changes
    """

    def __init__(self):
        self._observer: Optional[Observer] = None  # type: ignore[assignment]
        self._task: Optional[asyncio.Task] = None

    async def start(
        self,
        sync: ObsidianSync,
        tag: str = "#mnemosyne",
        subfolder: str = "Mnemosyne",
        watch_inbox: bool = True,
        import_tagged: bool = True,
    ) -> bool:
        """Start the file watcher in the background.

        Returns True if started successfully, False if watchdog is missing
        or the vault path does not exist.
        """
        if not HAS_WATCHDOG:
            logger.warning(
                "watchdog is not installed -- Obsidian file watcher disabled. "
                "Install with: pip install watchdog"
            )
            return False

        vault_path = sync.vault_path
        if not vault_path.exists():
            logger.warning("Vault path does not exist: %s", vault_path)
            return False

        loop = asyncio.get_running_loop()
        self._observer = Observer()

        if watch_inbox:
            inbox = vault_path / subfolder / "Inbox"
            inbox.mkdir(parents=True, exist_ok=True)
            inbox_handler = _InboxHandler(loop, sync)
            self._observer.schedule(inbox_handler, str(inbox), recursive=False)
            logger.info("Watching inbox: %s", inbox)

        if import_tagged:
            tag_handler = _TagHandler(loop, sync, tag, subfolder)
            self._observer.schedule(tag_handler, str(vault_path), recursive=True)
            logger.info("Watching vault for %s tags: %s", tag, vault_path)

        self._observer.daemon = True
        self._observer.start()
        logger.info("Obsidian watcher started")
        return True

    async def stop(self):
        """Stop the file watcher."""
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5)
            self._observer = None
            logger.info("Obsidian watcher stopped")

    @property
    def is_running(self) -> bool:
        return self._observer is not None and self._observer.is_alive()
