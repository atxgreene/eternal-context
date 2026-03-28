"""Emotional Intelligence -- detect user mood and adapt communication tone."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger("mnemosyne.emotional")


class Mood(Enum):
    FRUSTRATED = "frustrated"
    CONFUSED = "confused"
    EXCITED = "excited"
    NEUTRAL = "neutral"
    GRATEFUL = "grateful"
    IMPATIENT = "impatient"
    CURIOUS = "curious"


# Mood detection signals
MOOD_SIGNALS: dict[Mood, list[str]] = {
    Mood.FRUSTRATED: [
        "doesn't work", "not working", "broken", "stuck", "frustrated",
        "ugh", "wtf", "dammit", "come on", "why won't", "still not",
        "already told you", "i said", "wrong again", "useless",
    ],
    Mood.CONFUSED: [
        "i don't understand", "what do you mean", "confused", "huh",
        "can you explain", "makes no sense", "lost", "unclear",
        "what?", "how does that", "i'm not sure",
    ],
    Mood.EXCITED: [
        "amazing", "awesome", "incredible", "love it", "perfect",
        "brilliant", "genius", "fantastic", "wow", "omg", "let's go",
        "this is great", "finally", "yesss",
    ],
    Mood.GRATEFUL: [
        "thank you", "thanks", "appreciate", "helpful", "lifesaver",
        "exactly what i needed", "you're the best", "great job",
    ],
    Mood.IMPATIENT: [
        "hurry", "just do it", "quickly", "asap", "now", "faster",
        "stop explaining", "skip", "tl;dr", "just tell me",
        "get to the point", "enough",
    ],
    Mood.CURIOUS: [
        "tell me more", "how does", "what if", "interesting",
        "elaborate", "explain", "why does", "what about",
        "can you show", "I wonder",
    ],
}

# Tone adaptation per mood
TONE_GUIDELINES: dict[Mood, str] = {
    Mood.FRUSTRATED: "Be extra patient and empathetic. Acknowledge the frustration. Offer concrete next steps. Keep response focused and solution-oriented. Don't be verbose.",
    Mood.CONFUSED: "Explain simply with examples. Break complex ideas into steps. Use analogies. Ask clarifying questions. Don't assume knowledge.",
    Mood.EXCITED: "Match the energy! Be enthusiastic but still accurate. Build on their momentum. Suggest next steps to channel the excitement.",
    Mood.GRATEFUL: "Be warm and brief. Acknowledge their thanks naturally. Offer to help with anything else.",
    Mood.IMPATIENT: "Be extremely concise. Lead with the answer. Skip preamble. Use bullet points. No unnecessary explanation.",
    Mood.CURIOUS: "Go deeper. Provide rich context and connections. Share related insights. Encourage exploration.",
    Mood.NEUTRAL: "",  # No tone adjustment
}


@dataclass
class MoodReading:
    mood: Mood
    confidence: float  # 0.0-1.0
    signals_matched: list[str]
    tone_guidance: str


class EmotionalIntelligence:
    """Detects user emotional state and provides tone adaptation guidance."""

    def __init__(self):
        self._history: list[Mood] = []
        self._compiled = {
            mood: [s.lower() for s in signals]
            for mood, signals in MOOD_SIGNALS.items()
        }

    def detect_mood(self, text: str) -> MoodReading:
        """Analyze text for emotional signals."""
        lower = text.lower()
        scores: dict[Mood, list[str]] = {mood: [] for mood in Mood}

        for mood, signals in self._compiled.items():
            for signal in signals:
                if signal in lower:
                    scores[mood].append(signal)

        # Punctuation signals
        if text.count("!") >= 3:
            scores[Mood.EXCITED].append("multiple exclamation marks")
        if text.count("?") >= 3:
            scores[Mood.CONFUSED].append("multiple question marks")
        if text.isupper() and len(text) > 10:
            scores[Mood.FRUSTRATED].append("ALL CAPS")
            scores[Mood.IMPATIENT].append("ALL CAPS")

        # Short messages can indicate impatience
        if len(text.split()) <= 3 and not any(scores[Mood.GRATEFUL]):
            scores[Mood.IMPATIENT].append("very short message")

        # Find dominant mood
        best_mood = Mood.NEUTRAL
        best_count = 0
        best_signals = []
        for mood, matched in scores.items():
            if len(matched) > best_count:
                best_mood = mood
                best_count = len(matched)
                best_signals = matched

        confidence = min(1.0, best_count * 0.3) if best_count > 0 else 0.0

        # Track history for trend detection
        self._history.append(best_mood)
        if len(self._history) > 20:
            self._history = self._history[-20:]

        return MoodReading(
            mood=best_mood,
            confidence=confidence,
            signals_matched=best_signals,
            tone_guidance=TONE_GUIDELINES.get(best_mood, ""),
        )

    def get_mood_trend(self) -> dict:
        """Analyze mood trend over recent messages."""
        if not self._history:
            return {"trend": "neutral", "dominant": "neutral", "stability": 1.0}

        recent = self._history[-10:]
        counts = {}
        for mood in recent:
            counts[mood.value] = counts.get(mood.value, 0) + 1

        dominant = max(counts, key=counts.get)
        stability = counts[dominant] / len(recent)

        # Trend direction
        if len(recent) >= 4:
            first_half = recent[:len(recent)//2]
            second_half = recent[len(recent)//2:]
            neg_moods = {Mood.FRUSTRATED, Mood.IMPATIENT}
            neg_first = sum(1 for m in first_half if m in neg_moods)
            neg_second = sum(1 for m in second_half if m in neg_moods)
            if neg_second > neg_first:
                trend = "declining"
            elif neg_second < neg_first:
                trend = "improving"
            else:
                trend = "stable"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "dominant": dominant,
            "stability": round(stability, 2),
            "history": [m.value for m in recent],
        }

    def build_tone_instruction(self, reading: MoodReading) -> str:
        """Build a system prompt injection for tone adaptation."""
        if reading.mood == Mood.NEUTRAL or reading.confidence < 0.3:
            return ""
        return f"\n[Tone adaptation: User seems {reading.mood.value}. {reading.tone_guidance}]"
