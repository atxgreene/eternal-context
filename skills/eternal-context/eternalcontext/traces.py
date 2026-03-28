"""Decision Trace Layer -- immutable event sourcing for agent reasoning.

Every decision the agent makes is recorded as an immutable trace event:
- What context was available (SDI scores, entries selected)
- Which model was routed to and why (complexity score)
- What tools were called and their results
- Safety checks triggered
- Identity context injected

This makes every agent action debuggable, replayable, and auditable.
Answers the question: "Why did it do that?"
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional

from .memory.store import MemoryStore

logger = logging.getLogger("mnemosyne.traces")

TRACE_SCHEMA = """
CREATE TABLE IF NOT EXISTS decision_traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_number INTEGER NOT NULL,
    timestamp REAL NOT NULL,
    phase TEXT NOT NULL,
    event_type TEXT NOT NULL,
    data TEXT NOT NULL,
    duration_ms REAL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_traces_session ON decision_traces(session_id);
CREATE INDEX IF NOT EXISTS idx_traces_turn ON decision_traces(session_id, turn_number);
CREATE INDEX IF NOT EXISTS idx_traces_type ON decision_traces(event_type);
CREATE INDEX IF NOT EXISTS idx_traces_time ON decision_traces(timestamp);
"""


class TracePhase(Enum):
    """Pipeline phases for decision tracing."""
    INPUT = "input"
    SAFETY_CHECK = "safety_check"
    EMBEDDING = "embedding"
    PREDICTION = "prediction"
    CONTEXT_SELECTION = "context_selection"
    IDENTITY = "identity"
    ROUTING = "routing"
    GENERATION = "generation"
    TOOL_CALL = "tool_call"
    VALIDATION = "validation"
    STORAGE = "storage"
    LEARNING = "learning"
    CONSOLIDATION = "consolidation"
    OUTPUT = "output"


@dataclass
class TraceEvent:
    """A single immutable trace event."""
    phase: str
    event_type: str
    data: dict = field(default_factory=dict)
    duration_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)


class DecisionTracer:
    """Records immutable decision traces for every agent turn.

    Usage in agent.process():
        tracer = self.tracer.begin_turn(turn_number)
        tracer.record("context_selection", "sdi_scores", {...})
        tracer.record("routing", "model_selected", {...})
        ...
        await tracer.commit()
    """

    def __init__(self, store: MemoryStore, session_id: str):
        self.store = store
        self.session_id = session_id
        self._initialized = False

    async def initialize(self):
        """Create the traces table."""
        await self.store.db.executescript(TRACE_SCHEMA)
        await self.store.db.commit()
        self._initialized = True

    def begin_turn(self, turn_number: int) -> TurnTracer:
        """Start tracing a new conversation turn."""
        return TurnTracer(
            store=self.store,
            session_id=self.session_id,
            turn_number=turn_number,
        )

    async def get_turn_trace(self, turn_number: int) -> list[dict]:
        """Get all trace events for a specific turn."""
        rows = await self.store.db.execute_fetchall(
            """SELECT phase, event_type, data, duration_ms, timestamp
               FROM decision_traces
               WHERE session_id = ? AND turn_number = ?
               ORDER BY timestamp ASC""",
            (self.session_id, turn_number),
        )
        return [
            {
                "phase": r[0],
                "event_type": r[1],
                "data": json.loads(r[2]) if r[2] else {},
                "duration_ms": r[3],
                "timestamp": r[4],
            }
            for r in rows
        ]

    async def get_session_summary(self) -> dict:
        """Get a summary of all traces in this session."""
        rows = await self.store.db.execute_fetchall(
            """SELECT
                 COUNT(*) as total_events,
                 COUNT(DISTINCT turn_number) as turns,
                 SUM(duration_ms) as total_duration_ms,
                 MIN(timestamp) as first_event,
                 MAX(timestamp) as last_event
               FROM decision_traces
               WHERE session_id = ?""",
            (self.session_id,),
        )
        if not rows or rows[0][0] == 0:
            return {"events": 0, "turns": 0}

        r = rows[0]

        # Phase breakdown
        phase_rows = await self.store.db.execute_fetchall(
            """SELECT phase, COUNT(*), SUM(duration_ms)
               FROM decision_traces
               WHERE session_id = ?
               GROUP BY phase
               ORDER BY SUM(duration_ms) DESC""",
            (self.session_id,),
        )
        phases = {pr[0]: {"count": pr[1], "total_ms": round(pr[2] or 0, 1)} for pr in phase_rows}

        return {
            "events": r[0],
            "turns": r[1],
            "total_duration_ms": round(r[2] or 0, 1),
            "phases": phases,
        }

    async def get_recent_traces(self, limit: int = 50) -> list[dict]:
        """Get the most recent trace events across all turns."""
        rows = await self.store.db.execute_fetchall(
            """SELECT turn_number, phase, event_type, data, duration_ms, timestamp
               FROM decision_traces
               WHERE session_id = ?
               ORDER BY id DESC LIMIT ?""",
            (self.session_id, limit),
        )
        return [
            {
                "turn": r[0],
                "phase": r[1],
                "event_type": r[2],
                "data": json.loads(r[3]) if r[3] else {},
                "duration_ms": r[4],
            }
            for r in rows
        ]

    async def replay_turn(self, turn_number: int) -> str:
        """Reconstruct a human-readable replay of a turn's decision chain."""
        events = await self.get_turn_trace(turn_number)
        if not events:
            return f"No trace found for turn {turn_number}."

        lines = [f"Decision Trace: Turn {turn_number}"]
        lines.append("=" * 60)

        for e in events:
            phase = e["phase"].upper()
            etype = e["event_type"]
            ms = e["duration_ms"]
            data = e["data"]

            lines.append(f"\n[{phase}] {etype} ({ms:.1f}ms)")

            # Format data based on event type
            if etype == "sdi_scores" and "entries" in data:
                for entry in data["entries"][:5]:
                    lines.append(
                        f"  score={entry.get('score', 0):.3f} "
                        f"imp={entry.get('importance', 0):.2f} "
                        f"rel={entry.get('relevance', 0):.2f} "
                        f"| {entry.get('content', '')[:50]}"
                    )
            elif etype == "model_selected":
                lines.append(f"  Model: {data.get('model', '?')}")
                lines.append(f"  Complexity: {data.get('complexity', 0):.2f}")
                lines.append(f"  Reason: {data.get('reason', '?')}")
            elif etype == "tool_executed":
                lines.append(f"  Tool: {data.get('tool', '?')}")
                lines.append(f"  Result: {str(data.get('result', ''))[:100]}")
            elif etype == "safety_result":
                lines.append(f"  Passed: {data.get('passed', '?')}")
                if data.get("issues"):
                    for issue in data["issues"]:
                        lines.append(f"  Issue: {issue}")
            elif etype == "identity_context":
                lines.append(f"  User: {data.get('user_name', '?')}")
                lines.append(f"  Role: {data.get('user_role', '?')}")
            else:
                # Generic data display
                for k, v in list(data.items())[:5]:
                    val_str = str(v)[:80]
                    lines.append(f"  {k}: {val_str}")

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)


class TurnTracer:
    """Collects trace events for a single conversation turn, then commits them."""

    def __init__(self, store: MemoryStore, session_id: str, turn_number: int):
        self.store = store
        self.session_id = session_id
        self.turn_number = turn_number
        self._events: list[TraceEvent] = []
        self._phase_start: float = 0.0

    def start_phase(self):
        """Mark the start of a timed phase."""
        self._phase_start = time.perf_counter()

    def _elapsed_ms(self) -> float:
        if self._phase_start > 0:
            return (time.perf_counter() - self._phase_start) * 1000
        return 0.0

    def record(self, phase: str, event_type: str, data: Optional[dict] = None):
        """Record a trace event."""
        self._events.append(TraceEvent(
            phase=phase,
            event_type=event_type,
            data=data or {},
            duration_ms=self._elapsed_ms(),
        ))
        self._phase_start = time.perf_counter()  # Reset for next phase

    async def commit(self):
        """Write all trace events to the database (immutable, append-only)."""
        if not self._events:
            return

        for event in self._events:
            await self.store.db.execute(
                """INSERT INTO decision_traces
                   (session_id, turn_number, timestamp, phase, event_type, data, duration_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.session_id,
                    self.turn_number,
                    event.timestamp,
                    event.phase,
                    event.event_type,
                    json.dumps(event.data),
                    event.duration_ms,
                ),
            )
        await self.store.db.commit()
        logger.debug(f"Committed {len(self._events)} trace events for turn {self.turn_number}")
