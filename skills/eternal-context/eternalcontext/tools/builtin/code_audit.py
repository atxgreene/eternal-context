"""Code Audit Tool -- OWASP-based vulnerability scanning."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ...models.base import ToolSchema

AUDIT_SCHEMA = ToolSchema(
    name="code_audit",
    description="Scan code for security vulnerabilities (OWASP Top 10: SQL injection, XSS, command injection, hardcoded secrets, etc.)",
    parameters={
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "The code to audit"},
            "language": {"type": "string", "description": "Programming language (python, javascript, etc.)"},
        },
        "required": ["code"],
    },
)

VULNERABILITY_PATTERNS = {
    "SQL Injection": [
        (r'.execute\s*\(\s*f["\']', "F-string in SQL query", "high"),
        (r"\.format\s*\([^)]*%", "Format string in SQL", "high"),
        (r"SELECT.*\+.*request", "String concatenation in SQL", "high"),
    ],
    "XSS": [
        (r"innerHTML\s*=", "Direct innerHTML assignment", "medium"),
        (r"document\.write", "document.write usage", "medium"),
        (r"eval\s*\(", "eval() usage", "high"),
    ],
    "Path Traversal": [
        (r"open\s*\(\s*request\.", "File open with user input", "high"),
        (r"os\.path\.join.*request", "Path join with user input", "medium"),
    ],
    "Command Injection": [
        (r"os\.system\s*\(", "os.system() call", "high"),
        (r"subprocess.*shell\s*=\s*True", "subprocess shell=True", "high"),
        (r"os\.popen\s*\(", "os.popen() usage", "high"),
    ],
    "Hardcoded Secrets": [
        (r'(?:api_key|apikey)\s*=\s*["\'][^"\']{20,}', "Hardcoded API key", "high"),
        (r'(?:password|passwd|pwd)\s*=\s*["\'][^"\']{8,}', "Hardcoded password", "high"),
        (r'(?:secret|token)\s*=\s*["\'][^"\']{20,}', "Hardcoded secret/token", "high"),
    ],
    "Insecure Deserialization": [
        (r"pickle\.loads", "Pickle deserialization", "high"),
        (r"yaml\.load\s*\((?!.*Loader)", "Unsafe YAML load (no Loader)", "medium"),
    ],
    "Weak Cryptography": [
        (r"hashlib\.md5\b", "MD5 hash (weak)", "medium"),
        (r"hashlib\.sha1\b", "SHA1 hash (weak)", "low"),
    ],
    "Dangerous Imports": [
        (r"__import__\s*\(", "Dynamic import", "medium"),
        (r"importlib\.import_module.*input", "Dynamic import from user input", "high"),
    ],
}


@dataclass
class AuditFinding:
    category: str
    description: str
    severity: str  # "low", "medium", "high"
    line: int
    match: str


def audit_code(code: str, language: str = "python") -> dict:
    """Audit code for OWASP vulnerabilities. Returns structured report."""
    findings: list[AuditFinding] = []
    severity_counts = {"high": 0, "medium": 0, "low": 0}

    for category, patterns in VULNERABILITY_PATTERNS.items():
        for pattern, description, severity in patterns:
            for match in re.finditer(pattern, code, re.IGNORECASE | re.MULTILINE):
                line_num = code[:match.start()].count("\n") + 1
                findings.append(AuditFinding(
                    category=category,
                    description=description,
                    severity=severity,
                    line=line_num,
                    match=match.group()[:60],
                ))
                severity_counts[severity] += 1

    # Rating
    if severity_counts["high"] > 2:
        rating = "F"
    elif severity_counts["high"] > 0:
        rating = "D"
    elif severity_counts["medium"] > 2:
        rating = "C"
    elif severity_counts["medium"] > 0 or severity_counts["low"] > 3:
        rating = "B"
    else:
        rating = "A"

    return {
        "rating": rating,
        "findings": [
            {"category": f.category, "description": f.description,
             "severity": f.severity, "line": f.line, "match": f.match}
            for f in findings
        ],
        "counts": severity_counts,
        "total": len(findings),
    }


def create_audit_handler():
    """Create the code audit tool handler."""
    async def handler(args: dict) -> str:
        code = args.get("code", "")
        language = args.get("language", "python")
        if not code:
            return "Error: No code provided."

        result = audit_code(code, language)
        lines = [f"Security Audit: Grade {result['rating']}"]
        lines.append(f"Found {result['total']} issues ({result['counts']['high']} high, "
                      f"{result['counts']['medium']} medium, {result['counts']['low']} low)")

        for f in result["findings"][:10]:
            lines.append(f"  [{f['severity'].upper()}] Line {f['line']}: {f['category']} - {f['description']}")

        return "\n".join(lines)

    return AUDIT_SCHEMA, handler
