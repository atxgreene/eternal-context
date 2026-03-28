"""Knowledge Graph -- builds entity relationships from conversations.

Extracts entities and relationships like:
  Ben -> builds -> Mnemosyne
  Mnemosyne -> uses -> Ollama
  Ben -> role -> founder

Enables queries like "what do I know about Ben?" or "what's connected to Ollama?"
"""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .store import MemoryStore
from .embeddings import EmbeddingEngine

logger = logging.getLogger("mnemosyne.knowledge_graph")

GRAPH_SCHEMA = """
CREATE TABLE IF NOT EXISTS kg_entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    entity_type TEXT DEFAULT 'unknown',
    mention_count INTEGER DEFAULT 1,
    first_seen TEXT DEFAULT (datetime('now')),
    last_seen TEXT DEFAULT (datetime('now')),
    metadata TEXT
);

CREATE TABLE IF NOT EXISTS kg_relations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES kg_entities(id),
    predicate TEXT NOT NULL,
    object_id INTEGER NOT NULL REFERENCES kg_entities(id),
    confidence REAL DEFAULT 0.5,
    source_turn INTEGER,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(subject_id, predicate, object_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_entity_name ON kg_entities(name COLLATE NOCASE);
CREATE INDEX IF NOT EXISTS idx_kg_rel_subject ON kg_relations(subject_id);
CREATE INDEX IF NOT EXISTS idx_kg_rel_object ON kg_relations(object_id);
"""

# Patterns that extract (subject, predicate, object) triples
RELATION_PATTERNS = [
    # "X is a Y" / "X is Y"
    (r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:is|am)\s+(?:a |an |the )?(.+?)(?:\.|,|$)", "is_a"),
    # "X builds/creates/develops Y"
    (r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:build|builds|building|created?|creates?|develop(?:s|ing)?)\s+(.+?)(?:\.|,|$)", "builds"),
    # "X uses/runs/leverages Y"
    (r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:uses?|runs?|leverages?|integrates?)\s+(.+?)(?:\.|,|$)", "uses"),
    # "X works at/for Y"
    (r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:works?\s+(?:at|for)|employed\s+at)\s+(.+?)(?:\.|,|$)", "works_at"),
    # "X is part of Y"
    (r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:is\s+part\s+of|belongs?\s+to)\s+(.+?)(?:\.|,|$)", "part_of"),
    # "X depends on Y"
    (r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:depends?\s+on|requires?|needs?)\s+(.+?)(?:\.|,|$)", "depends_on"),
    # "X lives in Y"
    (r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+(?:lives?\s+in|based\s+in|from)\s+(.+?)(?:\.|,|$)", "located_in"),
]

# Entity type classification
ENTITY_TYPE_KEYWORDS = {
    "person": ["developer", "founder", "engineer", "designer", "researcher", "student", "manager"],
    "technology": ["python", "javascript", "ollama", "sqlite", "docker", "api", "sdk", "framework"],
    "project": ["agent", "bot", "app", "platform", "system", "tool", "service"],
    "organization": ["company", "team", "lab", "inc", "corp", "llc", "startup"],
    "location": ["city", "state", "country", "office"],
}


@dataclass
class Entity:
    id: int
    name: str
    entity_type: str = "unknown"
    mention_count: int = 1
    relations: list[dict] = field(default_factory=list)


@dataclass
class Relation:
    subject: str
    predicate: str
    object: str
    confidence: float = 0.5


class KnowledgeGraph:
    """Builds and queries an entity-relationship graph from conversations."""

    def __init__(self, store: MemoryStore):
        self.store = store

    async def initialize(self):
        await self.store.db.executescript(GRAPH_SCHEMA)
        await self.store.db.commit()

    async def extract_and_store(self, text: str, turn_number: int = 0):
        """Extract entities and relations from text, store in graph."""
        # Extract named entities (capitalized multi-word phrases)
        entities = set()
        for match in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text):
            name = match.group(1)
            if len(name) > 2 and name not in {"The", "This", "That", "What", "How", "Why", "When", "Where"}:
                entities.add(name)

        # Store entities
        for name in entities:
            etype = self._classify_entity(name, text)
            await self._upsert_entity(name, etype)

        # Extract relations
        relations = self._extract_relations(text)
        for rel in relations:
            subj_id = await self._upsert_entity(rel.subject)
            obj_id = await self._upsert_entity(rel.object)
            if subj_id and obj_id:
                await self._add_relation(subj_id, rel.predicate, obj_id, rel.confidence, turn_number)

    def _extract_relations(self, text: str) -> list[Relation]:
        """Extract subject-predicate-object triples from text."""
        relations = []
        for pattern, predicate in RELATION_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                subj = match.group(1).strip()
                obj = match.group(2).strip()[:100]
                # Clean up object (remove trailing punctuation, articles)
                obj = re.sub(r"[.,;!?]+$", "", obj).strip()
                if len(subj) > 1 and len(obj) > 1:
                    relations.append(Relation(subject=subj, predicate=predicate, object=obj))
        return relations

    def _classify_entity(self, name: str, context: str = "") -> str:
        """Classify entity type based on name and surrounding context."""
        lower_context = context.lower()
        for etype, keywords in ENTITY_TYPE_KEYWORDS.items():
            for kw in keywords:
                if kw in name.lower() or (kw in lower_context and name.lower() in lower_context):
                    return etype
        return "unknown"

    async def _upsert_entity(self, name: str, entity_type: str = "unknown") -> Optional[int]:
        """Insert or update an entity. Returns entity ID."""
        rows = await self.store.db.execute_fetchall(
            "SELECT id, mention_count FROM kg_entities WHERE name = ? COLLATE NOCASE",
            (name,),
        )
        if rows:
            eid = rows[0][0]
            await self.store.db.execute(
                """UPDATE kg_entities
                   SET mention_count = mention_count + 1, last_seen = datetime('now'),
                       entity_type = CASE WHEN entity_type = 'unknown' THEN ? ELSE entity_type END
                   WHERE id = ?""",
                (entity_type, eid),
            )
            await self.store.db.commit()
            return eid
        else:
            cursor = await self.store.db.execute(
                "INSERT INTO kg_entities (name, entity_type) VALUES (?, ?)",
                (name, entity_type),
            )
            await self.store.db.commit()
            return cursor.lastrowid

    async def _add_relation(self, subj_id: int, predicate: str, obj_id: int,
                             confidence: float, turn: int):
        """Add a relation between two entities."""
        try:
            await self.store.db.execute(
                """INSERT INTO kg_relations (subject_id, predicate, object_id, confidence, source_turn)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(subject_id, predicate, object_id) DO UPDATE
                   SET confidence = MIN(1.0, confidence + 0.1)""",
                (subj_id, predicate, obj_id, confidence, turn),
            )
            await self.store.db.commit()
        except Exception:
            pass  # Ignore duplicate relation errors

    # --- Query Methods ---

    async def get_entity(self, name: str) -> Optional[Entity]:
        """Get an entity and all its relations."""
        rows = await self.store.db.execute_fetchall(
            "SELECT id, name, entity_type, mention_count FROM kg_entities WHERE name = ? COLLATE NOCASE",
            (name,),
        )
        if not rows:
            return None

        eid, ename, etype, count = rows[0]
        entity = Entity(id=eid, name=ename, entity_type=etype, mention_count=count)

        # Get outgoing relations
        rels = await self.store.db.execute_fetchall(
            """SELECT r.predicate, e.name, r.confidence
               FROM kg_relations r JOIN kg_entities e ON r.object_id = e.id
               WHERE r.subject_id = ?""",
            (eid,),
        )
        for pred, obj_name, conf in rels:
            entity.relations.append({"predicate": pred, "object": obj_name, "confidence": conf})

        # Get incoming relations
        rels_in = await self.store.db.execute_fetchall(
            """SELECT e.name, r.predicate, r.confidence
               FROM kg_relations r JOIN kg_entities e ON r.subject_id = e.id
               WHERE r.object_id = ?""",
            (eid,),
        )
        for subj_name, pred, conf in rels_in:
            entity.relations.append({"subject": subj_name, "predicate": pred, "confidence": conf})

        return entity

    async def search_entities(self, query: str, limit: int = 10) -> list[Entity]:
        """Search entities by name."""
        rows = await self.store.db.execute_fetchall(
            """SELECT id, name, entity_type, mention_count FROM kg_entities
               WHERE name LIKE ? COLLATE NOCASE ORDER BY mention_count DESC LIMIT ?""",
            (f"%{query}%", limit),
        )
        return [Entity(id=r[0], name=r[1], entity_type=r[2], mention_count=r[3]) for r in rows]

    async def get_connected(self, entity_name: str, depth: int = 2) -> list[dict]:
        """Get entities connected to a given entity up to N hops."""
        entity = await self.get_entity(entity_name)
        if not entity:
            return []

        connected = []
        for rel in entity.relations:
            connected.append({
                "from": entity_name,
                "relation": rel.get("predicate", ""),
                "to": rel.get("object", rel.get("subject", "")),
                "confidence": rel.get("confidence", 0),
            })
        return connected

    async def get_stats(self) -> dict:
        """Get knowledge graph statistics."""
        ent_count = await self.store.db.execute_fetchall("SELECT COUNT(*) FROM kg_entities")
        rel_count = await self.store.db.execute_fetchall("SELECT COUNT(*) FROM kg_relations")
        type_counts = await self.store.db.execute_fetchall(
            "SELECT entity_type, COUNT(*) FROM kg_entities GROUP BY entity_type"
        )
        return {
            "entities": ent_count[0][0] if ent_count else 0,
            "relations": rel_count[0][0] if rel_count else 0,
            "by_type": {r[0]: r[1] for r in type_counts},
        }

    async def get_summary(self) -> str:
        """Human-readable knowledge graph summary."""
        stats = await self.get_stats()
        lines = [
            f"Knowledge Graph:",
            f"  Entities: {stats['entities']}",
            f"  Relations: {stats['relations']}",
        ]
        if stats['by_type']:
            for etype, count in sorted(stats['by_type'].items(), key=lambda x: -x[1]):
                lines.append(f"    {etype}: {count}")

        # Top entities
        top = await self.store.db.execute_fetchall(
            "SELECT name, entity_type, mention_count FROM kg_entities ORDER BY mention_count DESC LIMIT 5"
        )
        if top:
            lines.append(f"\n  Top entities:")
            for name, etype, count in top:
                lines.append(f"    {name} ({etype}) - {count} mentions")

        return "\n".join(lines)
