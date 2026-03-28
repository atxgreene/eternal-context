"""Validation Gates — two-stage check on responses before returning."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from .store import MemoryEntry
from ..models.base import BaseModel, Message

logger = logging.getLogger("mnemosyne.validation")


@dataclass
class ValidationResult:
    spec_compliant: bool = True
    judgment_score: float = 1.0
    issues: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.spec_compliant and self.judgment_score >= 0.6


class ValidationGate:
    """Two-stage validation: spec compliance + judgment quality."""

    def __init__(self, model: BaseModel, min_judgment_score: float = 0.6):
        self.model = model
        self.min_judgment = min_judgment_score

    async def validate_response(
        self,
        response: str,
        context_used: list[MemoryEntry],
        user_query: str,
    ) -> ValidationResult:
        """Run both validation stages."""
        result = ValidationResult()

        # Stage 1: Spec compliance — does it use context correctly?
        result.spec_compliant = self._check_spec_compliance(response, context_used)
        if not result.spec_compliant:
            result.issues.append("Response may contradict provided context")

        # Stage 2: Judgment quality — is the reasoning sound?
        result.judgment_score = await self._check_judgment_quality(response, user_query)
        if result.judgment_score < self.min_judgment:
            result.issues.append(f"Judgment score {result.judgment_score:.2f} below threshold {self.min_judgment}")

        if not result.passed:
            logger.warning(f"Validation failed: {result.issues}")

        return result

    def _check_spec_compliance(self, response: str, context: list[MemoryEntry]) -> bool:
        """Stage 1: Does the response align with the context it was given?

        Heuristic: check if response contradicts any high-importance context.
        """
        if not context:
            return True  # No context to contradict

        response_lower = response.lower()

        # Check for obvious contradictions
        contradiction_pairs = [
            ("yes", "no"), ("true", "false"), ("correct", "incorrect"),
            ("can", "cannot"), ("will", "won't"), ("is", "isn't"),
        ]

        for entry in context:
            if entry.importance < 0.7:
                continue  # Only check high-importance context
            entry_lower = entry.content.lower()
            for pos, neg in contradiction_pairs:
                if pos in entry_lower and neg in response_lower:
                    # Check if they're about the same subject (rough heuristic)
                    entry_words = set(entry_lower.split())
                    resp_words = set(response_lower.split())
                    overlap = entry_words & resp_words
                    if len(overlap) > 3:  # Sufficient topic overlap
                        return False
        return True

    async def _check_judgment_quality(self, response: str, query: str) -> float:
        """Stage 2: Is the reasoning sound? Score 0.0 - 1.0.

        Heuristic scoring (no LLM call — fast):
        """
        score = 0.7  # Base score

        # Longer, substantive responses score higher
        if len(response) > 100:
            score += 0.1
        if len(response) > 500:
            score += 0.05

        # Contains hedging language (sign of honest reasoning)
        hedge_words = {"however", "although", "but", "consider", "depends", "might"}
        if any(w in response.lower() for w in hedge_words):
            score += 0.05

        # Directly addresses the query terms
        query_words = set(query.lower().split())
        response_words = set(response.lower().split())
        coverage = len(query_words & response_words) / max(len(query_words), 1)
        score += coverage * 0.1

        # Penalize very short responses to complex queries
        if len(query) > 100 and len(response) < 50:
            score -= 0.2

        # Penalize error messages
        if response.startswith("[") and "error" in response.lower():
            score = 0.1

        return min(1.0, max(0.0, score))
