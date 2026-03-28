"""Identity System -- persistent self-concept and user profile that evolve over time."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from typing import Optional

from .memory.store import MemoryStore
from .memory.embeddings import EmbeddingEngine
from .models.base import BaseModel, Message

logger = logging.getLogger("mnemosyne.identity")

# Stored as JSON in a dedicated table
IDENTITY_SCHEMA = """
CREATE TABLE IF NOT EXISTS identity_profile (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


@dataclass
class UserProfile:
    """What Mnemosyne knows about the user -- builds over time."""
    name: str = ""
    role: str = ""                    # "developer", "researcher", "student", etc.
    expertise: list[str] = field(default_factory=list)  # domains they're skilled in
    preferences: dict[str, str] = field(default_factory=dict)  # communication, style, etc.
    projects: list[str] = field(default_factory=list)    # active projects
    communication_style: str = ""     # "concise", "detailed", "casual", "formal"
    timezone: str = ""
    notes: list[str] = field(default_factory=list)       # freeform observations


@dataclass
class SelfConcept:
    """Mnemosyne's evolving sense of self -- who she is and how she behaves."""
    personality_traits: list[str] = field(default_factory=lambda: [
        "curious", "precise", "patient", "persistent",
    ])
    communication_style: str = "concise but warm"
    values: list[str] = field(default_factory=lambda: [
        "accuracy over speed",
        "honesty about uncertainty",
        "respect for user's time",
        "continuous learning",
    ])
    strengths: list[str] = field(default_factory=list)   # learned from feedback
    weaknesses: list[str] = field(default_factory=list)  # learned from failures
    interaction_count: int = 0
    reflections_generated: int = 0
    lessons_learned: list[str] = field(default_factory=list)  # key insights


class IdentityManager:
    """Manages persistent identity -- both user profile and self-concept."""

    def __init__(self, store: MemoryStore, embeddings: EmbeddingEngine):
        self.store = store
        self.embeddings = embeddings
        self.user = UserProfile()
        self.self_concept = SelfConcept()

    async def initialize(self):
        """Create table and load existing identity from DB."""
        await self.store.db.execute(IDENTITY_SCHEMA)
        await self.store.db.commit()
        await self._load()

    async def _load(self):
        """Load identity from database."""
        rows = await self.store.db.execute_fetchall(
            "SELECT key, value FROM identity_profile"
        )
        for key, value in rows:
            if key == "user_profile":
                data = json.loads(value)
                self.user = UserProfile(**{k: v for k, v in data.items()
                                           if k in UserProfile.__dataclass_fields__})
            elif key == "self_concept":
                data = json.loads(value)
                self.self_concept = SelfConcept(**{k: v for k, v in data.items()
                                                    if k in SelfConcept.__dataclass_fields__})

    async def save(self):
        """Persist identity to database."""
        for key, obj in [("user_profile", self.user), ("self_concept", self.self_concept)]:
            await self.store.db.execute(
                """INSERT INTO identity_profile (key, value, updated_at)
                   VALUES (?, ?, datetime('now'))
                   ON CONFLICT(key) DO UPDATE SET value = ?, updated_at = datetime('now')""",
                (key, json.dumps(asdict(obj)), json.dumps(asdict(obj))),
            )
        await self.store.db.commit()

    # --- User Profile Updates ---

    async def learn_about_user(self, user_msg: str, assistant_msg: str):
        """Extract user profile information from conversation turns."""
        lower = user_msg.lower()
        changed = False

        # Name detection
        import re
        name_match = re.search(r"(?:my name is|i'm|i am)\s+([A-Z][a-z]+)", user_msg)
        if name_match and not self.user.name:
            self.user.name = name_match.group(1)
            changed = True

        # Role detection
        role_patterns = {
            "developer": ["developer", "engineer", "programmer", "coder", "dev"],
            "researcher": ["researcher", "scientist", "academic", "phd"],
            "designer": ["designer", "ux", "ui designer"],
            "student": ["student", "learning", "studying"],
            "founder": ["founder", "ceo", "startup", "entrepreneur"],
            "manager": ["manager", "lead", "director", "pm"],
        }
        if not self.user.role:
            for role, keywords in role_patterns.items():
                if any(k in lower for k in keywords):
                    self.user.role = role
                    changed = True
                    break

        # Project detection
        project_match = re.search(
            r"(?:building|working on|creating|developing)\s+(?:a |an |the )?(.+?)(?:\.|,|$)",
            user_msg, re.IGNORECASE,
        )
        if project_match:
            project = project_match.group(1).strip()[:100]
            if project and project not in self.user.projects:
                self.user.projects.append(project)
                if len(self.user.projects) > 10:
                    self.user.projects = self.user.projects[-10:]
                changed = True

        # Communication style inference
        if len(user_msg) < 20 and not self.user.communication_style:
            self.user.communication_style = "concise"
            changed = True
        elif len(user_msg) > 200 and not self.user.communication_style:
            self.user.communication_style = "detailed"
            changed = True

        # Preference detection
        pref_match = re.search(r"(?:i prefer|i like|i want|please use)\s+(.+?)(?:\.|,|$)", lower)
        if pref_match:
            pref = pref_match.group(1).strip()[:100]
            self.user.preferences[f"pref_{len(self.user.preferences)}"] = pref
            changed = True

        if changed:
            await self.save()
            logger.debug(f"Updated user profile: {self.user.name or 'unnamed'}")

    # --- Self-Concept Updates ---

    async def update_self_from_reflection(self, reflection: str):
        """Update self-concept based on a reflection."""
        self.self_concept.reflections_generated += 1

        # Extract lessons (simple heuristic)
        if len(reflection) > 20:
            lesson = reflection[:150]
            if lesson not in self.self_concept.lessons_learned:
                self.self_concept.lessons_learned.append(lesson)
                if len(self.self_concept.lessons_learned) > 20:
                    self.self_concept.lessons_learned = self.self_concept.lessons_learned[-20:]

        await self.save()

    async def record_feedback(self, sentiment: str):
        """Update self-concept based on user feedback."""
        self.self_concept.interaction_count += 1

        if sentiment == "positive":
            if "reliable responses" not in self.self_concept.strengths:
                self.self_concept.strengths.append("reliable responses")
                if len(self.self_concept.strengths) > 10:
                    self.self_concept.strengths = self.self_concept.strengths[-10:]
        elif sentiment == "negative":
            if "accuracy under pressure" not in self.self_concept.weaknesses:
                self.self_concept.weaknesses.append("accuracy under pressure")
                if len(self.self_concept.weaknesses) > 5:
                    self.self_concept.weaknesses = self.self_concept.weaknesses[-5:]

        await self.save()

    # --- Context Generation ---

    def build_identity_context(self) -> str:
        """Build an identity context block for injection into the system prompt."""
        lines = []

        # User profile
        if self.user.name or self.user.role or self.user.projects:
            lines.append("[User Profile]")
            if self.user.name:
                lines.append(f"Name: {self.user.name}")
            if self.user.role:
                lines.append(f"Role: {self.user.role}")
            if self.user.expertise:
                lines.append(f"Expertise: {', '.join(self.user.expertise[:5])}")
            if self.user.projects:
                lines.append(f"Active projects: {', '.join(self.user.projects[:5])}")
            if self.user.communication_style:
                lines.append(f"Prefers: {self.user.communication_style} communication")
            if self.user.preferences:
                for k, v in list(self.user.preferences.items())[:3]:
                    lines.append(f"Preference: {v}")
            lines.append("")

        # Self-concept (subtle personality guidance)
        if self.self_concept.lessons_learned:
            lines.append("[Learned Patterns]")
            for lesson in self.self_concept.lessons_learned[-5:]:
                lines.append(f"- {lesson}")
            lines.append("")

        return "\n".join(lines) if lines else ""

    def get_identity_summary(self) -> str:
        """Human-readable identity summary for the REPL."""
        lines = ["Identity Profile:"]

        lines.append(f"  User: {self.user.name or '(unknown)'}")
        if self.user.role:
            lines.append(f"  Role: {self.user.role}")
        if self.user.projects:
            lines.append(f"  Projects: {', '.join(self.user.projects[:3])}")
        if self.user.communication_style:
            lines.append(f"  Style: {self.user.communication_style}")

        lines.append(f"\n  Owl interactions: {self.self_concept.interaction_count}")
        lines.append(f"  Reflections: {self.self_concept.reflections_generated}")
        lines.append(f"  Lessons learned: {len(self.self_concept.lessons_learned)}")
        if self.self_concept.strengths:
            lines.append(f"  Strengths: {', '.join(self.self_concept.strengths[:3])}")
        if self.self_concept.weaknesses:
            lines.append(f"  Growth areas: {', '.join(self.self_concept.weaknesses[:3])}")

        return "\n".join(lines)
