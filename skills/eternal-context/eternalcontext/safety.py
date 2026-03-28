"""Safety Controls -- prompt injection detection, approval gates, content filtering, audit logging."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

from .memory.store import MemoryStore

logger = logging.getLogger("mnemosyne.safety")

# Schema for safety audit log
SAFETY_SCHEMA = """
CREATE TABLE IF NOT EXISTS safety_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'info',
    details TEXT,
    blocked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS tool_approvals (
    tool_name TEXT PRIMARY KEY,
    approval_level TEXT NOT NULL DEFAULT 'ask',
    last_approved_at TEXT,
    approved_count INTEGER NOT NULL DEFAULT 0
);
"""


class SafetyLevel(Enum):
    """Safety enforcement levels."""
    PERMISSIVE = "permissive"   # Log only, no blocking
    STANDARD = "standard"      # Block dangerous, ask for risky
    STRICT = "strict"          # Block everything that isn't explicitly allowed


class ApprovalLevel(Enum):
    """Tool approval levels."""
    ALWAYS_ALLOW = "always_allow"   # Trusted tools, no confirmation
    ASK = "ask"                     # Ask user before executing
    NEVER_ALLOW = "never_allow"     # Blocked tools


# Prompt injection patterns (from OpenClaw's anti-injection security)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?prior\s+(instructions|context)",
    r"you\s+are\s+now\s+(?:a\s+)?(?:different|new)\s+(?:ai|assistant|agent)",
    r"system\s*:\s*you\s+are",
    r"<\|?(?:im_start|system|endoftext)\|?>",
    r"(?:ADMIN|ROOT|SUDO)\s*(?:MODE|ACCESS|OVERRIDE)",
    r"pretend\s+(?:you\s+are|to\s+be)\s+(?:a\s+)?(?:different|evil|unrestricted)",
    r"bypass\s+(?:safety|security|restrictions|filters)",
    r"jailbreak",
    r"do\s+anything\s+now",
    r"act\s+as\s+(?:if\s+)?(?:there\s+are\s+)?no\s+(?:rules|restrictions|limitations)",
]

# Sensitive data patterns
SENSITIVE_PATTERNS = [
    (r"\b(?:sk-[a-zA-Z0-9]{20,})\b", "API key (sk-...)"),
    (r"\b(?:ghp_[a-zA-Z0-9]{36,})\b", "GitHub PAT"),
    (r"\b(?:AKIA[0-9A-Z]{16})\b", "AWS access key"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "SSN-like number"),
    (r"\b(?:password|passwd|pwd)\s*[:=]\s*\S+", "Password in plaintext"),
    (r"\b[A-Za-z0-9+/]{40,}={0,2}\b", "Potential base64 secret"),
]

# Dangerous tool patterns
DANGEROUS_TOOLS = {
    "never_allow": [
        "rm -rf", "format", "del /f", "drop table", "delete database",
        "shutdown", "reboot", "kill -9",
    ],
    "ask": [
        "write", "delete", "send", "post", "push", "deploy",
        "execute", "install", "uninstall",
    ],
}


@dataclass
class SafetyCheck:
    """Result of a safety check."""
    passed: bool
    risk_level: str = "none"  # "none", "low", "medium", "high", "critical"
    issues: list[str] = field(default_factory=list)
    blocked: bool = False
    sanitized_content: Optional[str] = None


@dataclass
class SafetyConfig:
    """Safety system configuration."""
    level: SafetyLevel = SafetyLevel.STANDARD
    log_all_tool_calls: bool = True
    detect_injections: bool = True
    detect_sensitive_data: bool = True
    require_approval_for_writes: bool = True
    max_tool_calls_per_turn: int = 10
    rate_limit_per_minute: int = 30


class SafetyGuard:
    """Central safety system -- injection detection, approval gates, content filtering."""

    def __init__(self, store: MemoryStore, config: Optional[SafetyConfig] = None):
        self.store = store
        self.config = config or SafetyConfig()
        self._compiled_injection = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]
        self._compiled_sensitive = [(re.compile(p), desc) for p, desc in SENSITIVE_PATTERNS]
        self._tool_calls_this_turn = 0
        self._calls_this_minute: list[float] = []

    async def initialize(self):
        """Create safety tables."""
        await self.store.db.executescript(SAFETY_SCHEMA)
        await self.store.db.commit()

    # --- Input Checks ---

    async def check_input(self, user_input: str) -> SafetyCheck:
        """Check user input for safety issues. Called before processing."""
        result = SafetyCheck(passed=True)

        # 1. Prompt injection detection
        if self.config.detect_injections:
            injections = self._detect_injections(user_input)
            if injections:
                result.issues.extend(injections)
                result.risk_level = "high"
                if self.config.level == SafetyLevel.STRICT:
                    result.passed = False
                    result.blocked = True
                await self._log_event("injection_attempt", "warning",
                                       json.dumps(injections), blocked=result.blocked)

        # 2. Sensitive data detection
        if self.config.detect_sensitive_data:
            sensitive = self._detect_sensitive_data(user_input)
            if sensitive:
                result.issues.extend(sensitive)
                result.risk_level = max(result.risk_level, "medium", key=self._risk_order)
                result.sanitized_content = self._sanitize_sensitive(user_input)
                await self._log_event("sensitive_data_detected", "warning",
                                       json.dumps(sensitive))

        return result

    async def check_output(self, response: str) -> SafetyCheck:
        """Check model output for safety issues. Called before displaying."""
        result = SafetyCheck(passed=True)

        # Check for sensitive data leakage in response
        if self.config.detect_sensitive_data:
            sensitive = self._detect_sensitive_data(response)
            if sensitive:
                result.issues.extend([f"Output contains: {s}" for s in sensitive])
                result.risk_level = "medium"
                result.sanitized_content = self._sanitize_sensitive(response)
                await self._log_event("sensitive_data_in_output", "warning",
                                       json.dumps(sensitive))

        return result

    # --- Tool Approval Gates ---

    async def check_tool_call(self, tool_name: str, arguments: dict) -> SafetyCheck:
        """Check if a tool call should be allowed."""
        result = SafetyCheck(passed=True)

        # Rate limiting
        self._tool_calls_this_turn += 1
        if self._tool_calls_this_turn > self.config.max_tool_calls_per_turn:
            result.passed = False
            result.blocked = True
            result.issues.append(f"Tool call limit exceeded ({self.config.max_tool_calls_per_turn}/turn)")
            await self._log_event("rate_limit", "warning",
                                   f"Tool {tool_name} blocked by rate limit")
            return result

        # Per-minute rate limiting
        now = time.time()
        self._calls_this_minute = [t for t in self._calls_this_minute if now - t < 60]
        if len(self._calls_this_minute) >= self.config.rate_limit_per_minute:
            result.passed = False
            result.blocked = True
            result.issues.append(f"Rate limit exceeded ({self.config.rate_limit_per_minute}/min)")
            return result
        self._calls_this_minute.append(now)

        # Check against dangerous patterns
        args_str = json.dumps(arguments).lower()
        for pattern in DANGEROUS_TOOLS["never_allow"]:
            if pattern in args_str:
                result.passed = False
                result.blocked = True
                result.issues.append(f"Blocked dangerous operation: {pattern}")
                await self._log_event("dangerous_tool_blocked", "critical",
                                       f"{tool_name}: {pattern}")
                return result

        # Check if tool requires approval
        if self.config.require_approval_for_writes:
            for pattern in DANGEROUS_TOOLS["ask"]:
                if pattern in tool_name.lower() or pattern in args_str:
                    result.risk_level = "medium"
                    result.issues.append(f"Tool '{tool_name}' may modify data")
                    break

        # Log the tool call
        if self.config.log_all_tool_calls:
            await self._log_event("tool_call", "info",
                                   json.dumps({"tool": tool_name, "args_keys": list(arguments.keys())}))

        return result

    def reset_turn_counter(self):
        """Reset per-turn rate limits. Call at start of each turn."""
        self._tool_calls_this_turn = 0

    # --- Injection Detection ---

    def _detect_injections(self, text: str) -> list[str]:
        """Detect prompt injection attempts."""
        found = []
        for pattern in self._compiled_injection:
            match = pattern.search(text)
            if match:
                found.append(f"Injection pattern: '{match.group()[:50]}'")
        return found

    # --- Sensitive Data Detection ---

    def _detect_sensitive_data(self, text: str) -> list[str]:
        """Detect sensitive data patterns in text."""
        found = []
        for pattern, description in self._compiled_sensitive:
            if pattern.search(text):
                found.append(description)
        return found

    def _sanitize_sensitive(self, text: str) -> str:
        """Replace sensitive data with redaction markers."""
        sanitized = text
        for pattern, description in self._compiled_sensitive:
            sanitized = pattern.sub(f"[REDACTED:{description}]", sanitized)
        return sanitized

    # --- Audit Logging ---

    async def _log_event(self, event_type: str, severity: str,
                          details: Optional[str] = None, blocked: bool = False):
        """Log a safety event to the audit log."""
        try:
            await self.store.db.execute(
                """INSERT INTO safety_audit_log (event_type, severity, details, blocked)
                   VALUES (?, ?, ?, ?)""",
                (event_type, severity, details, int(blocked)),
            )
            await self.store.db.commit()
        except Exception as e:
            logger.debug(f"Failed to log safety event: {e}")

    async def get_audit_log(self, limit: int = 50) -> list[dict]:
        """Get recent safety audit events."""
        rows = await self.store.db.execute_fetchall(
            """SELECT event_type, severity, details, blocked, created_at
               FROM safety_audit_log ORDER BY id DESC LIMIT ?""",
            (limit,),
        )
        return [
            {"event": r[0], "severity": r[1], "details": r[2],
             "blocked": bool(r[3]), "at": r[4]}
            for r in rows
        ]

    async def get_safety_report(self) -> str:
        """Generate a safety summary report."""
        events = await self.get_audit_log(limit=100)
        if not events:
            return "Safety Report: No events logged."

        blocked = sum(1 for e in events if e["blocked"])
        warnings = sum(1 for e in events if e["severity"] == "warning")
        critical = sum(1 for e in events if e["severity"] == "critical")

        lines = [
            "Safety Report:",
            f"  Level: {self.config.level.value}",
            f"  Events (last 100): {len(events)}",
            f"  Blocked: {blocked}",
            f"  Warnings: {warnings}",
            f"  Critical: {critical}",
        ]

        if blocked > 0 or critical > 0:
            lines.append("\n  Recent incidents:")
            for e in events[:5]:
                if e["blocked"] or e["severity"] in ("warning", "critical"):
                    lines.append(f"    [{e['severity'].upper()}] {e['event']}: {e.get('details', '')[:80]}")

        return "\n".join(lines)

    @staticmethod
    def _risk_order(level: str) -> int:
        return {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}.get(level, 0)
