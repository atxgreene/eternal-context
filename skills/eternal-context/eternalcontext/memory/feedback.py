"""Feedback Calibrator — adjusts memory importance based on user sentiment."""

from __future__ import annotations

import logging
from typing import Optional

from .store import MemoryStore

logger = logging.getLogger("mnemosyne.feedback")


class FeedbackCalibrator:
    """Detects user sentiment and adjusts importance of recently-used context."""

    POSITIVE_SIGNALS = {
        "thanks", "thank you", "great", "perfect", "good", "exactly",
        "helpful", "nice", "awesome", "correct", "right", "yes",
        "love it", "well done", "spot on", "nailed it",
    }
    NEGATIVE_SIGNALS = {
        "wrong", "incorrect", "no", "not right", "bad", "mistake",
        "that's not", "you're wrong", "nope", "false", "inaccurate",
        "not what i", "try again",
    }

    def __init__(
        self,
        store: MemoryStore,
        boost_delta: float = 0.15,
        penalty_delta: float = 0.1,
    ):
        self.store = store
        self.boost_delta = boost_delta
        self.penalty_delta = penalty_delta

    def detect_sentiment(self, text: str) -> Optional[str]:
        """Returns 'positive', 'negative', or None."""
        lower = text.lower().strip()
        # Check multi-word signals first
        for signal in self.POSITIVE_SIGNALS:
            if signal in lower:
                return "positive"
        for signal in self.NEGATIVE_SIGNALS:
            if signal in lower:
                return "negative"
        return None

    async def calibrate(self, user_text: str, recent_entry_ids: list[int]):
        """Adjust importance of recently-used context entries based on feedback."""
        sentiment = self.detect_sentiment(user_text)
        if sentiment is None or not recent_entry_ids:
            return

        if sentiment == "positive":
            await self.store.adjust_importance(recent_entry_ids, self.boost_delta)
            logger.debug(f"Boosted importance of {len(recent_entry_ids)} entries (+{self.boost_delta})")
        elif sentiment == "negative":
            await self.store.adjust_importance(recent_entry_ids, -self.penalty_delta)
            logger.debug(f"Penalized importance of {len(recent_entry_ids)} entries (-{self.penalty_delta})")
