"""System tools -- shell execution, web fetch, system info."""

from __future__ import annotations

import asyncio
import os
import platform
import time

from ...models.base import ToolSchema

SHELL_SCHEMA = ToolSchema(
    name="shell",
    description="Execute a shell command and return the output. Use for system operations, git, pip, etc.",
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to execute"},
            "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)"},
        },
        "required": ["command"],
    },
)

WEB_FETCH_SCHEMA = ToolSchema(
    name="web_fetch",
    description="Fetch the text content of a URL. Returns the page text (HTML stripped).",
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "URL to fetch"},
            "max_chars": {"type": "integer", "description": "Max characters to return (default 5000)"},
        },
        "required": ["url"],
    },
)

SYSTEM_INFO_SCHEMA = ToolSchema(
    name="system_info",
    description="Get system information: OS, CPU, memory, Python version, disk usage.",
    parameters={"type": "object", "properties": {}},
)

# Blocked shell commands
BLOCKED_PATTERNS = [
    "rm -rf /", "rm -rf ~", "format ", "mkfs", ":(){:|:&};:",
    "dd if=", "chmod 777 /", "> /dev/sd", "shutdown", "reboot",
]


def create_system_handlers():
    """Create system tool handlers."""

    async def shell(args: dict) -> str:
        command = args.get("command", "")
        timeout = args.get("timeout", 30)
        if not command:
            return "Error: No command provided."

        # Safety check
        cmd_lower = command.lower()
        for blocked in BLOCKED_PATTERNS:
            if blocked in cmd_lower:
                return f"Error: Blocked dangerous command pattern: {blocked}"

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=timeout
            )
            output = stdout.decode("utf-8", errors="replace")
            errors = stderr.decode("utf-8", errors="replace")

            result = []
            if output.strip():
                result.append(output.strip()[:5000])
            if errors.strip():
                result.append(f"STDERR: {errors.strip()[:1000]}")
            result.append(f"Exit code: {proc.returncode}")

            return "\n".join(result) if result else "(no output)"
        except asyncio.TimeoutError:
            return f"Error: Command timed out after {timeout}s"
        except Exception as e:
            return f"Error executing command: {e}"

    async def web_fetch(args: dict) -> str:
        url = args.get("url", "")
        max_chars = args.get("max_chars", 5000)
        if not url:
            return "Error: No URL provided."
        if not url.startswith(("http://", "https://")):
            url = f"https://{url}"

        try:
            import httpx
            async with httpx.AsyncClient(follow_redirects=True, timeout=15) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                content = resp.text

                # Strip HTML tags (simple)
                import re
                text = re.sub(r"<script[^>]*>.*?</script>", "", content, flags=re.DOTALL)
                text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL)
                text = re.sub(r"<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text).strip()

                return text[:max_chars]
        except Exception as e:
            return f"Error fetching {url}: {e}"

    async def system_info(args: dict) -> str:
        import shutil
        lines = [
            f"OS: {platform.system()} {platform.release()}",
            f"Machine: {platform.machine()}",
            f"Python: {platform.python_version()}",
            f"Processor: {platform.processor() or 'unknown'}",
        ]
        try:
            disk = shutil.disk_usage("/")
            lines.append(f"Disk: {disk.free // (1024**3)}GB free / {disk.total // (1024**3)}GB total")
        except Exception:
            pass
        try:
            import psutil
            mem = psutil.virtual_memory()
            lines.append(f"RAM: {mem.available // (1024**3)}GB free / {mem.total // (1024**3)}GB total")
        except ImportError:
            pass
        return "\n".join(lines)

    return [
        (SHELL_SCHEMA, shell),
        (WEB_FETCH_SCHEMA, web_fetch),
        (SYSTEM_INFO_SCHEMA, system_info),
    ]
