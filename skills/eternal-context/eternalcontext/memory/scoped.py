"""Task-Scoped Context — classifies queries and adjusts SDI weights per task type."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from ..models.base import Message


class TaskType(Enum):
    PLANNING = "planning"
    IMPLEMENTATION = "implementation"
    REVIEW = "review"
    DEBUGGING = "debugging"
    RESEARCH = "research"
    GENERAL = "general"


# SDI weight overrides per task type
TASK_WEIGHT_OVERRIDES: dict[TaskType, dict] = {
    TaskType.PLANNING: {
        "importance": 0.5,   # Domain knowledge matters most
        "recency": 0.1,     # Historical context is valuable
        "uniqueness": 0.2,
        "relevance": 0.2,
    },
    TaskType.IMPLEMENTATION: {
        "importance": 0.3,
        "recency": 0.3,     # Recent decisions matter most
        "uniqueness": 0.1,
        "relevance": 0.3,   # Code-specific relevance
    },
    TaskType.REVIEW: {
        "importance": 0.3,
        "recency": 0.1,
        "uniqueness": 0.3,  # Specs and unique requirements
        "relevance": 0.3,
    },
    TaskType.DEBUGGING: {
        "importance": 0.2,
        "recency": 0.4,     # What just happened matters most
        "uniqueness": 0.1,
        "relevance": 0.3,
    },
    TaskType.RESEARCH: {
        "importance": 0.4,
        "recency": 0.1,
        "uniqueness": 0.3,  # Diverse sources
        "relevance": 0.2,
    },
    TaskType.GENERAL: None,  # Use default weights
}

# Keywords for classification
TASK_PATTERNS: dict[TaskType, list[str]] = {
    TaskType.PLANNING: [
        "plan", "design", "architect", "strategy", "approach",
        "how should", "what's the best way", "roadmap", "propose",
    ],
    TaskType.IMPLEMENTATION: [
        "implement", "build", "create", "write code", "add feature",
        "code", "function", "class", "module", "script",
    ],
    TaskType.REVIEW: [
        "review", "check", "evaluate", "assess", "audit",
        "look at", "feedback on", "is this correct", "verify",
    ],
    TaskType.DEBUGGING: [
        "debug", "fix", "error", "bug", "broken", "crash",
        "not working", "fails", "issue", "problem", "traceback",
    ],
    TaskType.RESEARCH: [
        "research", "investigate", "explore", "find out", "learn about",
        "what is", "how does", "compare", "analyze",
    ],
}


class TaskScopeClassifier:
    """Classifies user queries by task type for scoped context injection."""

    def classify(
        self,
        query: str,
        conversation_context: Optional[list[Message]] = None,
    ) -> TaskType:
        """Classify the current query into a task type."""
        lower = query.lower()

        scores: dict[TaskType, float] = {t: 0.0 for t in TaskType}
        for task_type, patterns in TASK_PATTERNS.items():
            for pattern in patterns:
                if pattern in lower:
                    scores[task_type] += 1.0

        # Boost based on conversation context
        if conversation_context:
            recent = conversation_context[-4:]
            for msg in recent:
                msg_lower = msg.content.lower()
                for task_type, patterns in TASK_PATTERNS.items():
                    for pattern in patterns:
                        if pattern in msg_lower:
                            scores[task_type] += 0.3

        best = max(scores, key=scores.get)
        if scores[best] > 0:
            return best
        return TaskType.GENERAL

    def get_memory_filter(self, task_type: TaskType) -> Optional[dict]:
        """Return SDI weight overrides for the task type."""
        return TASK_WEIGHT_OVERRIDES.get(task_type)
