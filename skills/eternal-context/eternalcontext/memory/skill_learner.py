"""Skill Auto-Learner -- detects repeated workflows and creates cached skills."""

from __future__ import annotations

import hashlib
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .store import MemoryStore

logger = logging.getLogger("mnemosyne.skill_learner")


@dataclass
class LearnedSkill:
    name: str
    trigger_pattern: str
    cached_response: str
    times_used: int = 0
    times_triggered: int = 0
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)


class SkillLearner:
    """Watches for repeated query patterns and auto-creates cached skills.

    After a query pattern appears N times with similar responses,
    the learner creates a skill that short-circuits future queries.
    """

    def __init__(
        self,
        store: MemoryStore,
        creation_threshold: int = 3,
        similarity_threshold: float = 0.8,
    ):
        self.store = store
        self.threshold = creation_threshold
        self.sim_threshold = similarity_threshold
        self.skills: dict[str, LearnedSkill] = {}
        self._pattern_counts: dict[str, list[dict]] = defaultdict(list)

    def _normalize_query(self, query: str) -> str:
        """Normalize a query to its pattern (lowercase, strip specifics)."""
        # Remove numbers, normalize whitespace
        import re
        normalized = re.sub(r'\d+', 'N', query.lower().strip())
        normalized = re.sub(r'\s+', ' ', normalized)
        # Keep first 50 chars as the pattern key
        return normalized[:50]

    def record_interaction(self, query: str, response: str):
        """Record a query/response pair for pattern detection."""
        pattern = self._normalize_query(query)
        self._pattern_counts[pattern].append({
            "query": query,
            "response": response,
            "time": time.time(),
        })

        # Check if pattern has reached threshold
        if len(self._pattern_counts[pattern]) >= self.threshold:
            self._maybe_create_skill(pattern)

    def _maybe_create_skill(self, pattern: str):
        """Create a skill if the pattern is consistent enough."""
        if pattern in self.skills:
            return  # Already a skill

        interactions = self._pattern_counts[pattern]
        if len(interactions) < self.threshold:
            return

        # Check if responses are similar enough
        responses = [i["response"] for i in interactions[-self.threshold:]]
        if not self._responses_similar(responses):
            return

        # Create skill
        skill_name = f"auto_{hashlib.md5(pattern.encode()).hexdigest()[:8]}"
        skill = LearnedSkill(
            name=skill_name,
            trigger_pattern=pattern,
            cached_response=responses[-1],  # Use most recent response
        )
        self.skills[skill_name] = skill
        logger.info(f"Auto-learned skill '{skill_name}' from pattern: {pattern[:40]}")

    def _responses_similar(self, responses: list[str]) -> bool:
        """Check if responses are similar enough to cache."""
        if len(responses) < 2:
            return False

        # Simple word-overlap similarity
        base_words = set(responses[0].lower().split())
        for resp in responses[1:]:
            resp_words = set(resp.lower().split())
            if not base_words or not resp_words:
                continue
            overlap = len(base_words & resp_words) / max(len(base_words | resp_words), 1)
            if overlap < self.sim_threshold:
                return False
        return True

    def match_skill(self, query: str) -> Optional[LearnedSkill]:
        """Check if a query matches a learned skill."""
        pattern = self._normalize_query(query)
        for skill in self.skills.values():
            if skill.trigger_pattern == pattern:
                skill.times_used += 1
                skill.last_used = time.time()
                return skill
        return None

    def get_stats(self) -> dict:
        return {
            "skills_learned": len(self.skills),
            "patterns_tracked": len(self._pattern_counts),
            "top_skills": sorted(
                [(s.name, s.times_used) for s in self.skills.values()],
                key=lambda x: -x[1],
            )[:5],
        }
