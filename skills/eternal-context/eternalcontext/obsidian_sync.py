"""Obsidian Vault Sync -- bidirectional sync between Mnemosyne memory and Obsidian.

Exports Mnemosyne's knowledge graph, goals, identity, sessions, mood journal,
and daily notes as Obsidian-compatible markdown with YAML frontmatter and
[[wikilinks]]. Imports user-created notes from an inbox folder and tagged notes.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import aiofiles
import aiofiles.os

if TYPE_CHECKING:
    from .agent import MnemosyneAgent

logger = logging.getLogger("mnemosyne.obsidian")

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class SyncState:
    """Persistent sync state for incremental updates."""
    last_sync_utc: str = ""
    exported_files: dict[str, str] = field(default_factory=dict)  # path -> md5/mtime
    imported_files: list[str] = field(default_factory=list)
    vault_path: str = ""


@dataclass
class SyncResult:
    """Result of a sync operation."""
    exported: int = 0
    imported: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        parts = [f"exported {self.exported}", f"imported {self.imported}"]
        if self.skipped:
            parts.append(f"skipped {self.skipped}")
        if self.errors:
            parts.append(f"{len(self.errors)} errors")
        return ", ".join(parts)


# ---------------------------------------------------------------------------
# Frontmatter helpers
# ---------------------------------------------------------------------------

def _frontmatter(meta: dict) -> str:
    """Render a YAML frontmatter block."""
    lines = ["---"]
    for key, value in meta.items():
        if isinstance(value, list):
            if not value:
                lines.append(f"{key}: []")
            else:
                lines.append(f"{key}:")
                for item in value:
                    lines.append(f"  - {item}")
        elif isinstance(value, bool):
            lines.append(f"{key}: {'true' if value else 'false'}")
        elif isinstance(value, (int, float)):
            lines.append(f"{key}: {value}")
        else:
            # Escape strings that could be misread
            val = str(value)
            if any(c in val for c in ":#{}[]|>&*!"):
                lines.append(f'{key}: "{val}"')
            else:
                lines.append(f"{key}: {val}")
    lines.append("---")
    return "\n".join(lines)


def _wikilink(name: str) -> str:
    """Create an Obsidian [[wikilink]]."""
    # Sanitise characters that Obsidian cannot use in note names
    safe = re.sub(r'[\\/:*?"<>|#^[\]]', "", name).strip()
    return f"[[{safe}]]"


def _progress_bar_md(progress: float, width: int = 20) -> str:
    """Unicode progress bar for markdown."""
    filled = int(progress * width)
    empty = width - filled
    bar = "\u2588" * filled + "\u2591" * empty
    return f"`{bar}` {progress * 100:.0f}%"


def _sanitise_filename(name: str) -> str:
    """Make a string safe for use as a filename."""
    return re.sub(r'[\\/:*?"<>|]', "-", name).strip()


# ---------------------------------------------------------------------------
# Core sync engine
# ---------------------------------------------------------------------------

class ObsidianSync:
    """Bidirectional sync between Mnemosyne memory and an Obsidian vault."""

    def __init__(self, agent: MnemosyneAgent, vault_path: str | Path, subfolder: str = "Mnemosyne"):
        self.agent = agent
        self.vault_path = Path(vault_path)
        self.subfolder = subfolder
        self.mnem_root = self.vault_path / subfolder
        self._state = SyncState(vault_path=str(self.vault_path))
        self._state_path = self.mnem_root / ".sync_state.json"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def full_sync(self) -> SyncResult:
        """Run a full bidirectional sync."""
        result = SyncResult()
        await self._ensure_directories()
        await self._load_state()

        # Export: Mnemosyne -> Obsidian
        try:
            result.exported += await self._export_knowledge_graph()
        except Exception as exc:
            logger.error("Knowledge graph export failed: %s", exc, exc_info=True)
            result.errors.append(f"knowledge_graph: {exc}")

        try:
            result.exported += await self._export_goals()
        except Exception as exc:
            logger.error("Goals export failed: %s", exc, exc_info=True)
            result.errors.append(f"goals: {exc}")

        try:
            result.exported += await self._export_identity()
        except Exception as exc:
            logger.error("Identity export failed: %s", exc, exc_info=True)
            result.errors.append(f"identity: {exc}")

        try:
            result.exported += await self._export_memory_index()
        except Exception as exc:
            logger.error("Memory index export failed: %s", exc, exc_info=True)
            result.errors.append(f"memory_index: {exc}")

        try:
            result.exported += await self._export_mood_journal()
        except Exception as exc:
            logger.error("Mood journal export failed: %s", exc, exc_info=True)
            result.errors.append(f"mood_journal: {exc}")

        try:
            result.exported += await self._export_daily_note()
        except Exception as exc:
            logger.error("Daily note export failed: %s", exc, exc_info=True)
            result.errors.append(f"daily_note: {exc}")

        # Import: Obsidian -> Mnemosyne
        try:
            imported, skipped = await self._import_inbox()
            result.imported += imported
            result.skipped += skipped
        except Exception as exc:
            logger.error("Inbox import failed: %s", exc, exc_info=True)
            result.errors.append(f"inbox: {exc}")

        try:
            imported = await self._import_tagged_notes()
            result.imported += imported
        except Exception as exc:
            logger.error("Tagged import failed: %s", exc, exc_info=True)
            result.errors.append(f"tagged: {exc}")

        # Persist state
        self._state.last_sync_utc = datetime.now(timezone.utc).isoformat()
        await self._save_state()

        logger.info("Obsidian sync complete: %s", result)
        return result

    async def export_session(self, session_id: str, summary: str, highlights: list[str] | None = None) -> int:
        """Export a single session summary to the Sessions folder."""
        await self._ensure_directories()
        now = datetime.now()
        filename = f"{now.strftime('%Y-%m-%d_%H-%M')}.md"
        sessions_dir = self.mnem_root / "Sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        filepath = sessions_dir / filename

        meta = {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M"),
            "source": "mnemosyne",
            "type": "session",
            "session_id": session_id[:8],
            "tags": ["mnemosyne", "session"],
        }

        body_lines = [_frontmatter(meta), "", f"# Session {now.strftime('%Y-%m-%d %H:%M')}", ""]
        body_lines.append("## Summary")
        body_lines.append(summary or "(no summary)")
        body_lines.append("")

        if highlights:
            body_lines.append("## Highlights")
            for h in highlights:
                body_lines.append(f"- {h}")
            body_lines.append("")

        await self._write_file(filepath, "\n".join(body_lines))
        logger.debug("Exported session to %s", filepath)
        return 1

    async def export_query_results(self, query: str, results: list[dict]) -> int:
        """Export specific memories matching a query."""
        await self._ensure_directories()
        safe_name = _sanitise_filename(query)[:60]
        filepath = self.mnem_root / f"Query - {safe_name}.md"

        meta = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": "mnemosyne",
            "type": "query_export",
            "query": query,
            "tags": ["mnemosyne", "export"],
        }

        body_lines = [_frontmatter(meta), "", f"# Query: {query}", ""]
        for i, r in enumerate(results, 1):
            content = r.get("content", "")
            score = r.get("score", 0)
            source = r.get("source", "memory")
            body_lines.append(f"### Result {i} (score: {score:.2f}, source: {source})")
            body_lines.append(content)
            body_lines.append("")

        await self._write_file(filepath, "\n".join(body_lines))
        return 1

    async def import_file(self, path: str | Path) -> bool:
        """Import a single file into Mnemosyne memory."""
        filepath = Path(path)
        if not filepath.exists() or filepath.suffix.lower() != ".md":
            logger.warning("Cannot import %s: not a markdown file", path)
            return False

        content = await self._read_file(filepath)
        if not content:
            return False

        # Strip frontmatter for storage
        clean = self._strip_frontmatter(content)
        if not clean.strip():
            return False

        # Split into chunks and store
        chunks = self._chunk_text(clean, max_chars=1500)
        stored = 0
        for chunk in chunks:
            if len(chunk.strip()) < 20:
                continue
            embedding = self.agent.embeddings.encode_one(chunk)
            token_count = self.agent.embeddings.estimate_tokens(chunk)
            await self.agent.store.add_entry(
                content=f"[Imported from {filepath.name}] {chunk}",
                role="memory",
                importance=0.6,
                embedding=embedding,
                token_count=token_count,
                session_id=self.agent.session_id,
            )
            stored += 1

        logger.info("Imported %d chunks from %s", stored, filepath.name)
        return stored > 0

    async def search_vault(self, query: str, max_results: int = 20) -> list[dict]:
        """Search the Obsidian vault for files containing the query."""
        results = []
        query_lower = query.lower()

        if not self.vault_path.exists():
            return results

        for md_file in self.vault_path.rglob("*.md"):
            # Skip hidden dirs and the .obsidian folder
            if any(part.startswith(".") for part in md_file.relative_to(self.vault_path).parts):
                continue
            try:
                content = await self._read_file(md_file)
                if content and query_lower in content.lower():
                    # Find the matching line for context
                    snippet = ""
                    for line in content.split("\n"):
                        if query_lower in line.lower():
                            snippet = line.strip()[:200]
                            break
                    results.append({
                        "path": str(md_file.relative_to(self.vault_path)),
                        "name": md_file.stem,
                        "snippet": snippet,
                    })
                    if len(results) >= max_results:
                        break
            except Exception:
                continue

        return results

    async def get_status(self) -> dict:
        """Get vault sync status."""
        await self._load_state()
        file_count = 0
        if self.mnem_root.exists():
            file_count = sum(1 for _ in self.mnem_root.rglob("*.md"))

        inbox_count = 0
        inbox = self.mnem_root / "Inbox"
        if inbox.exists():
            inbox_count = sum(1 for _ in inbox.glob("*.md"))

        return {
            "vault_path": str(self.vault_path),
            "mnemosyne_root": str(self.mnem_root),
            "last_sync": self._state.last_sync_utc or "never",
            "exported_files": file_count,
            "inbox_pending": inbox_count,
            "imported_total": len(self._state.imported_files),
        }

    # ------------------------------------------------------------------
    # Export implementations
    # ------------------------------------------------------------------

    async def _export_knowledge_graph(self) -> int:
        """Export the knowledge graph as linked Obsidian notes."""
        if not self.agent.knowledge_graph:
            return 0

        kg = self.agent.knowledge_graph
        stats = await kg.get_stats()
        if stats["entities"] == 0:
            return 0

        # Fetch all entities
        rows = await self.agent.store.db.execute_fetchall(
            "SELECT id, name, entity_type, mention_count, first_seen, last_seen FROM kg_entities ORDER BY mention_count DESC"
        )
        # Fetch all relations
        rel_rows = await self.agent.store.db.execute_fetchall(
            """SELECT s.name, r.predicate, o.name, r.confidence
               FROM kg_relations r
               JOIN kg_entities s ON r.subject_id = s.id
               JOIN kg_entities o ON r.object_id = o.id
               ORDER BY r.confidence DESC"""
        )

        meta = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": "mnemosyne",
            "type": "knowledge_graph",
            "entities": stats["entities"],
            "relations": stats["relations"],
            "tags": ["mnemosyne", "knowledge-graph"],
        }

        body = [_frontmatter(meta), "", "# Knowledge Graph", ""]
        body.append(f"> {stats['entities']} entities, {stats['relations']} relations")
        body.append("")

        # Entities by type
        entities_by_type: dict[str, list[tuple]] = {}
        for eid, name, etype, count, first, last in rows:
            entities_by_type.setdefault(etype, []).append((name, count, first, last))

        for etype, entities in sorted(entities_by_type.items()):
            body.append(f"## {etype.title()}")
            body.append("")
            for name, count, first, last in entities:
                body.append(f"- {_wikilink(name)} ({count} mentions, first seen {first[:10] if first else 'unknown'})")
            body.append("")

        # Relations table
        if rel_rows:
            body.append("## Relationships")
            body.append("")
            body.append("| Subject | Relation | Object | Confidence |")
            body.append("|---------|----------|--------|------------|")
            for subj, pred, obj, conf in rel_rows:
                body.append(f"| {_wikilink(subj)} | {pred} | {_wikilink(obj)} | {conf:.2f} |")
            body.append("")

        filepath = self.mnem_root / "Knowledge Graph.md"
        await self._write_file(filepath, "\n".join(body))
        return 1

    async def _export_goals(self) -> int:
        """Export goals with progress bars."""
        if not self.agent.goals:
            return 0

        all_goals = await self.agent.goals.get_all_goals()
        if not all_goals:
            return 0

        meta = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": "mnemosyne",
            "type": "goals",
            "active_count": sum(1 for g in all_goals if g.status == "active"),
            "completed_count": sum(1 for g in all_goals if g.status == "completed"),
            "tags": ["mnemosyne", "goals"],
        }

        body = [_frontmatter(meta), "", "# Goals", ""]

        active = [g for g in all_goals if g.status == "active"]
        completed = [g for g in all_goals if g.status == "completed"]

        if active:
            body.append("## Active")
            body.append("")
            for g in active:
                bar = _progress_bar_md(g.progress)
                priority_icon = {"high": "\U0001f534", "medium": "\U0001f7e1", "low": "\U0001f7e2"}.get(
                    g.priority, "\u26aa"
                )
                body.append(f"### {priority_icon} {g.title}")
                body.append(f"- **Progress:** {bar}")
                body.append(f"- **Priority:** {g.priority}")
                if g.description:
                    body.append(f"- **Details:** {g.description}")
                body.append(f"- **Created:** {g.created_at[:10] if g.created_at else 'unknown'}")
                body.append(f"- **Updated:** {g.updated_at[:10] if g.updated_at else 'unknown'}")
                body.append("")

        if completed:
            body.append("## Completed")
            body.append("")
            for g in completed:
                body.append(f"- ~~{g.title}~~ (completed)")
            body.append("")

        filepath = self.mnem_root / "Goals.md"
        await self._write_file(filepath, "\n".join(body))
        return 1

    async def _export_identity(self) -> int:
        """Export user profile and self-concept."""
        if not self.agent.identity:
            return 0

        user = self.agent.identity.user
        self_concept = self.agent.identity.self_concept

        meta = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": "mnemosyne",
            "type": "identity",
            "tags": ["mnemosyne", "identity"],
        }

        body = [_frontmatter(meta), "", "# Identity", ""]

        body.append("## User Profile")
        body.append("")
        if user.name:
            body.append(f"- **Name:** {user.name}")
        if user.role:
            body.append(f"- **Role:** {user.role}")
        if user.expertise:
            body.append(f"- **Expertise:** {', '.join(user.expertise)}")
        if user.projects:
            body.append(f"- **Projects:** {', '.join(_wikilink(p) for p in user.projects)}")
        if user.communication_style:
            body.append(f"- **Communication style:** {user.communication_style}")
        if user.timezone:
            body.append(f"- **Timezone:** {user.timezone}")
        if user.preferences:
            body.append("- **Preferences:**")
            for k, v in user.preferences.items():
                body.append(f"  - {v}")
        if user.notes:
            body.append("- **Notes:**")
            for n in user.notes:
                body.append(f"  - {n}")
        body.append("")

        body.append("## Self-Concept")
        body.append("")
        body.append(f"- **Personality:** {', '.join(self_concept.personality_traits)}")
        body.append(f"- **Communication style:** {self_concept.communication_style}")
        body.append(f"- **Values:** {', '.join(self_concept.values)}")
        if self_concept.strengths:
            body.append(f"- **Strengths:** {', '.join(self_concept.strengths)}")
        if self_concept.weaknesses:
            body.append(f"- **Growth areas:** {', '.join(self_concept.weaknesses)}")
        body.append(f"- **Interactions:** {self_concept.interaction_count}")
        body.append(f"- **Reflections generated:** {self_concept.reflections_generated}")
        body.append("")

        if self_concept.lessons_learned:
            body.append("## Lessons Learned")
            body.append("")
            for lesson in self_concept.lessons_learned:
                body.append(f"- {lesson}")
            body.append("")

        filepath = self.mnem_root / "Identity.md"
        await self._write_file(filepath, "\n".join(body))
        return 1

    async def _export_memory_index(self) -> int:
        """Export Tier 3 anchors as a searchable index."""
        rows = await self.agent.store.db.execute_fetchall(
            """SELECT id, summary, entity_list, importance, created_at, access_count
               FROM memory_anchors ORDER BY importance DESC LIMIT 500"""
        )
        if not rows:
            return 0

        meta = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": "mnemosyne",
            "type": "memory_index",
            "anchor_count": len(rows),
            "tags": ["mnemosyne", "memory-index"],
        }

        body = [_frontmatter(meta), "", "# Memory Index", ""]
        body.append(f"> {len(rows)} long-term memory anchors")
        body.append("")

        body.append("| # | Summary | Importance | Accesses | Created |")
        body.append("|---|---------|------------|----------|---------|")
        for aid, summary, entities, importance, created, access in rows:
            summary_short = (summary[:80] + "...") if len(summary) > 80 else summary
            # Replace newlines in summary for table compat
            summary_short = summary_short.replace("\n", " ").replace("|", "/")
            created_short = created[:10] if created else ""
            body.append(f"| {aid} | {summary_short} | {importance:.2f} | {access} | {created_short} |")
        body.append("")

        filepath = self.mnem_root / "Memory Index.md"
        await self._write_file(filepath, "\n".join(body))
        return 1

    async def _export_mood_journal(self) -> int:
        """Export emotional trends over time."""
        if not self.agent.emotional:
            return 0

        trend = self.agent.emotional.get_mood_trend()

        meta = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "source": "mnemosyne",
            "type": "mood_journal",
            "dominant_mood": trend.get("dominant", "neutral"),
            "trend": trend.get("trend", "stable"),
            "tags": ["mnemosyne", "mood", "journal"],
        }

        body = [_frontmatter(meta), "", "# Mood Journal", ""]
        body.append(f"- **Dominant mood:** {trend.get('dominant', 'neutral')}")
        body.append(f"- **Trend:** {trend.get('trend', 'stable')}")
        body.append(f"- **Stability:** {trend.get('stability', 1.0):.0%}")
        body.append("")

        history = trend.get("history", [])
        if history:
            body.append("## Recent Mood History")
            body.append("")
            mood_emoji = {
                "frustrated": "\U0001f624",
                "confused": "\U0001f615",
                "excited": "\U0001f929",
                "neutral": "\U0001f610",
                "grateful": "\U0001f60a",
                "impatient": "\u23f1\ufe0f",
                "curious": "\U0001f914",
            }
            for i, mood in enumerate(history, 1):
                emoji = mood_emoji.get(mood, "\u26aa")
                body.append(f"{i}. {emoji} {mood}")
            body.append("")

        filepath = self.mnem_root / "Mood Journal.md"
        await self._write_file(filepath, "\n".join(body))
        return 1

    async def _export_daily_note(self) -> int:
        """Export a daily digest of what was learned today."""
        today = datetime.now().strftime("%Y-%m-%d")
        daily_dir = self.mnem_root / "Daily Notes"
        daily_dir.mkdir(parents=True, exist_ok=True)
        filepath = daily_dir / f"{today}.md"

        # Gather today's data
        today_entries = await self.agent.store.db.execute_fetchall(
            """SELECT content, role, importance, created_at FROM memory_entries
               WHERE date(created_at) = ? ORDER BY created_at ASC""",
            (today,),
        )

        if not today_entries:
            return 0

        meta = {
            "date": today,
            "source": "mnemosyne",
            "type": "daily_note",
            "entries": len(today_entries),
            "tags": ["mnemosyne", "daily-note"],
        }

        body = [_frontmatter(meta), "", f"# {today}", ""]

        # Summary stats
        user_msgs = [e for e in today_entries if e[1] == "user"]
        asst_msgs = [e for e in today_entries if e[1] == "assistant"]
        memory_msgs = [e for e in today_entries if e[1] == "memory"]
        body.append(f"- **Messages:** {len(user_msgs)} user, {len(asst_msgs)} assistant")
        if memory_msgs:
            body.append(f"- **Memories stored:** {len(memory_msgs)}")
        body.append("")

        # Key topics (high-importance entries)
        important = sorted(today_entries, key=lambda e: e[2], reverse=True)[:10]
        if important:
            body.append("## Key Topics")
            body.append("")
            for content, role, importance, created_at in important:
                time_str = created_at[11:16] if len(created_at) > 16 else ""
                snippet = content[:150].replace("\n", " ")
                body.append(f"- `{time_str}` [{role}] {snippet}")
            body.append("")

        # Goals touched today
        if self.agent.goals:
            active_goals = await self.agent.goals.get_active_goals()
            today_goals = [g for g in active_goals if g.updated_at and g.updated_at.startswith(today)]
            if today_goals:
                body.append("## Goals Updated")
                body.append("")
                for g in today_goals:
                    bar = _progress_bar_md(g.progress)
                    body.append(f"- {g.title}: {bar}")
                body.append("")

        await self._write_file(filepath, "\n".join(body))
        return 1

    # ------------------------------------------------------------------
    # Import implementations
    # ------------------------------------------------------------------

    async def _import_inbox(self) -> tuple[int, int]:
        """Import files from Mnemosyne/Inbox/, move to Imported/ after."""
        inbox = self.mnem_root / "Inbox"
        imported_dir = self.mnem_root / "Imported"

        if not inbox.exists():
            return 0, 0

        imported = 0
        skipped = 0

        for md_file in inbox.glob("*.md"):
            filename = md_file.name
            if filename in self._state.imported_files:
                skipped += 1
                continue

            success = await self.import_file(md_file)
            if success:
                # Move to Imported/
                imported_dir.mkdir(parents=True, exist_ok=True)
                dest = imported_dir / filename
                counter = 1
                while dest.exists():
                    stem = md_file.stem
                    dest = imported_dir / f"{stem}_{counter}{md_file.suffix}"
                    counter += 1
                try:
                    shutil.move(str(md_file), str(dest))
                except Exception as exc:
                    logger.warning("Could not move %s to Imported: %s", filename, exc)

                self._state.imported_files.append(filename)
                imported += 1
            else:
                skipped += 1

        return imported, skipped

    async def _import_tagged_notes(self) -> int:
        """Scan vault for notes with #mnemosyne tag and import new ones."""
        if not self.vault_path.exists():
            return 0

        imported = 0
        tag = "#mnemosyne"

        for md_file in self.vault_path.rglob("*.md"):
            # Skip Mnemosyne's own folder and hidden dirs
            try:
                rel = md_file.relative_to(self.vault_path)
            except ValueError:
                continue
            if str(rel).startswith(self.subfolder):
                continue
            if any(part.startswith(".") for part in rel.parts):
                continue

            # Check if already imported
            file_key = str(rel)
            if file_key in self._state.imported_files:
                continue

            try:
                content = await self._read_file(md_file)
            except Exception:
                continue

            if not content or tag not in content:
                continue

            success = await self.import_file(md_file)
            if success:
                self._state.imported_files.append(file_key)
                imported += 1

        return imported

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _ensure_directories(self):
        """Create the Mnemosyne subfolder structure in the vault."""
        for subdir in ["Sessions", "Daily Notes", "Inbox", "Imported"]:
            (self.mnem_root / subdir).mkdir(parents=True, exist_ok=True)

    async def _write_file(self, path: Path, content: str):
        """Write content to a file asynchronously."""
        path.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(str(path), "w", encoding="utf-8") as f:
            await f.write(content)

    async def _read_file(self, path: Path) -> str:
        """Read file content asynchronously."""
        async with aiofiles.open(str(path), "r", encoding="utf-8") as f:
            return await f.read()

    async def _load_state(self):
        """Load persistent sync state."""
        if self._state_path.exists():
            try:
                async with aiofiles.open(str(self._state_path), "r", encoding="utf-8") as f:
                    data = json.loads(await f.read())
                self._state = SyncState(**{k: v for k, v in data.items() if k in SyncState.__dataclass_fields__})
            except Exception as exc:
                logger.warning("Could not load sync state: %s", exc)
                self._state = SyncState(vault_path=str(self.vault_path))

    async def _save_state(self):
        """Persist sync state."""
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(str(self._state_path), "w", encoding="utf-8") as f:
            await f.write(json.dumps(asdict(self._state), indent=2))

    @staticmethod
    def _strip_frontmatter(content: str) -> str:
        """Remove YAML frontmatter from markdown content."""
        if content.startswith("---"):
            end = content.find("---", 3)
            if end != -1:
                return content[end + 3:].strip()
        return content

    @staticmethod
    def _chunk_text(text: str, max_chars: int = 1500) -> list[str]:
        """Split text into chunks, preferring paragraph boundaries."""
        paragraphs = re.split(r"\n\n+", text)
        chunks: list[str] = []
        current = ""

        for para in paragraphs:
            if len(current) + len(para) + 2 > max_chars and current:
                chunks.append(current.strip())
                current = para
            else:
                current = f"{current}\n\n{para}" if current else para

        if current.strip():
            chunks.append(current.strip())

        return chunks

    @staticmethod
    def detect_vault_path() -> Optional[Path]:
        """Attempt to auto-detect the Obsidian vault path.

        Looks for common Obsidian vault indicators:
        1. .obsidian folder in common locations
        2. Environment variable OBSIDIAN_VAULT_PATH
        """
        import os

        # 1. Check environment variable
        env_path = os.environ.get("OBSIDIAN_VAULT_PATH")
        if env_path:
            p = Path(env_path)
            if p.exists() and (p / ".obsidian").exists():
                return p

        # 2. Check common locations
        home = Path.home()
        candidates = [
            home / "Documents" / "Obsidian",
            home / "Obsidian",
            home / "Documents" / "Notes",
            home / "Notes",
            home / "OneDrive" / "Documents" / "Obsidian",
        ]

        for candidate in candidates:
            if candidate.exists():
                # Look for .obsidian folder in subdirectories (each is a vault)
                for sub in candidate.iterdir():
                    if sub.is_dir() and (sub / ".obsidian").exists():
                        return sub
                # Maybe the candidate itself is the vault
                if (candidate / ".obsidian").exists():
                    return candidate

        return None
