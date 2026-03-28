"""Conversation Export/Import -- backup and restore memory."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from .memory.store import MemoryStore
from .memory.embeddings import EmbeddingEngine

logger = logging.getLogger("mnemosyne.export")


class MemoryExporter:
    """Export and import memory for backup, migration, or sharing."""

    def __init__(self, store: MemoryStore):
        self.store = store

    async def export_json(self, output_path: str, include_embeddings: bool = False) -> dict:
        """Export all memory to a JSON file."""
        entries = await self.store.get_entries(limit=100000)
        anchors = await self.store.get_anchors(limit=100000)
        sessions = await self.store.get_recent_sessions(limit=1000)

        data = {
            "format": "mnemosyne_export_v1",
            "exported_at": datetime.utcnow().isoformat(),
            "stats": {
                "entries": len(entries),
                "anchors": len(anchors),
                "sessions": len(sessions),
            },
            "entries": [
                {
                    "id": e.id,
                    "tier": e.tier,
                    "role": e.role,
                    "content": e.content,
                    "importance": e.importance,
                    "recency": e.recency,
                    "uniqueness": e.uniqueness,
                    "token_count": e.token_count,
                    "created_at": e.created_at,
                    "session_id": e.session_id,
                    "metadata": e.metadata,
                }
                for e in entries
            ],
            "anchors": [
                {
                    "id": a.id,
                    "summary": a.summary,
                    "entities": a.entities,
                    "importance": a.importance,
                    "created_at": a.created_at,
                }
                for a in anchors
            ],
            "sessions": sessions,
        }

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Exported {len(entries)} entries to {output_path}")
        return data["stats"]

    async def import_json(
        self,
        input_path: str,
        embeddings: EmbeddingEngine,
        merge: bool = True,
    ) -> dict:
        """Import memory from a JSON export file.

        Args:
            merge: If True, add to existing memory. If False, replace.
        """
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if data.get("format") != "mnemosyne_export_v1":
            raise ValueError(f"Unknown export format: {data.get('format')}")

        imported = {"entries": 0, "anchors": 0, "skipped": 0}

        # Import entries
        for entry_data in data.get("entries", []):
            content = entry_data.get("content", "")
            if not content:
                imported["skipped"] += 1
                continue

            embedding = embeddings.encode_one(content)
            await self.store.add_entry(
                content=content,
                role=entry_data.get("role", "memory"),
                importance=entry_data.get("importance", 0.5),
                embedding=embedding,
                token_count=entry_data.get("token_count", len(content) // 4),
                tier=entry_data.get("tier", 1),
                metadata=entry_data.get("metadata"),
            )
            imported["entries"] += 1

        # Import anchors
        for anchor_data in data.get("anchors", []):
            summary = anchor_data.get("summary", "")
            if not summary:
                continue
            embedding = embeddings.encode_one(summary)
            await self.store.add_anchor(
                summary=summary,
                entities=anchor_data.get("entities", []),
                embedding=embedding,
                source_entry_ids=[],
                importance=anchor_data.get("importance", 0.5),
            )
            imported["anchors"] += 1

        logger.info(
            f"Imported {imported['entries']} entries, "
            f"{imported['anchors']} anchors from {input_path}"
        )
        return imported

    async def export_conversation(self, session_id: str, output_path: str) -> int:
        """Export a single conversation session."""
        entries = await self.store.get_session_entries(session_id)
        lines = []
        for e in entries:
            lines.append(f"[{e.role}] ({e.created_at}) {e.content}")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(lines))

        return len(entries)
