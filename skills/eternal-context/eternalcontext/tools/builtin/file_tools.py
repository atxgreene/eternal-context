"""File operation tools -- read, write, list, search files."""

from __future__ import annotations

import os
from pathlib import Path

from ...models.base import ToolSchema

READ_FILE_SCHEMA = ToolSchema(
    name="read_file",
    description="Read the contents of a file. Returns the text content.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read"},
            "max_lines": {"type": "integer", "description": "Max lines to return (default 200)"},
        },
        "required": ["path"],
    },
)

WRITE_FILE_SCHEMA = ToolSchema(
    name="write_file",
    description="Write content to a file. Creates the file if it doesn't exist.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to write to"},
            "content": {"type": "string", "description": "Content to write"},
            "append": {"type": "boolean", "description": "Append instead of overwrite (default false)"},
        },
        "required": ["path", "content"],
    },
)

LIST_DIR_SCHEMA = ToolSchema(
    name="list_directory",
    description="List files and directories in a path.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory path (default: current dir)"},
            "pattern": {"type": "string", "description": "Glob pattern filter (e.g. '*.py')"},
        },
    },
)

SEARCH_FILES_SCHEMA = ToolSchema(
    name="search_files",
    description="Search for text content across files in a directory.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Text to search for"},
            "path": {"type": "string", "description": "Directory to search in (default: current dir)"},
            "pattern": {"type": "string", "description": "File pattern (e.g. '*.py')"},
        },
        "required": ["query"],
    },
)

# Safety: directories that are never writable
BLOCKED_PATHS = {"/etc", "/usr", "/bin", "/sbin", "/var", "/boot", "C:\\Windows", "C:\\Program Files"}


def _is_safe_path(path: str) -> bool:
    """Check if a path is safe to read/write."""
    resolved = str(Path(path).resolve())
    for blocked in BLOCKED_PATHS:
        if resolved.startswith(blocked):
            return False
    return True


def create_file_handlers():
    """Create file tool handlers."""

    async def read_file(args: dict) -> str:
        path = args.get("path", "")
        max_lines = args.get("max_lines", 200)
        if not path:
            return "Error: No path provided."
        if not _is_safe_path(path):
            return f"Error: Access denied to {path}"
        try:
            p = Path(path)
            if not p.exists():
                return f"Error: File not found: {path}"
            if p.stat().st_size > 1_000_000:
                return f"Error: File too large ({p.stat().st_size} bytes). Max 1MB."
            lines = p.read_text(encoding="utf-8", errors="replace").split("\n")
            if len(lines) > max_lines:
                lines = lines[:max_lines]
                lines.append(f"\n... ({len(lines)} more lines truncated)")
            return "\n".join(lines)
        except Exception as e:
            return f"Error reading {path}: {e}"

    async def write_file(args: dict) -> str:
        path = args.get("path", "")
        content = args.get("content", "")
        append = args.get("append", False)
        if not path:
            return "Error: No path provided."
        if not _is_safe_path(path):
            return f"Error: Access denied to {path}"
        try:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            p.write_text(content, encoding="utf-8") if not append else open(p, mode).write(content)
            return f"Written {len(content)} chars to {path}"
        except Exception as e:
            return f"Error writing {path}: {e}"

    async def list_directory(args: dict) -> str:
        path = args.get("path", ".")
        pattern = args.get("pattern", "*")
        try:
            p = Path(path)
            if not p.exists():
                return f"Error: Directory not found: {path}"
            entries = sorted(p.glob(pattern))[:100]
            lines = []
            for entry in entries:
                kind = "DIR " if entry.is_dir() else "FILE"
                size = entry.stat().st_size if entry.is_file() else 0
                lines.append(f"  {kind} {entry.name} ({size:,} bytes)" if entry.is_file() else f"  {kind} {entry.name}/")
            return f"{len(entries)} entries in {path}:\n" + "\n".join(lines) if lines else f"No matches in {path}"
        except Exception as e:
            return f"Error listing {path}: {e}"

    async def search_files(args: dict) -> str:
        query = args.get("query", "")
        path = args.get("path", ".")
        pattern = args.get("pattern", "*.py")
        if not query:
            return "Error: No query provided."
        try:
            p = Path(path)
            results = []
            for f in p.rglob(pattern):
                if f.is_file() and f.stat().st_size < 500_000:
                    try:
                        content = f.read_text(encoding="utf-8", errors="replace")
                        for i, line in enumerate(content.split("\n"), 1):
                            if query.lower() in line.lower():
                                results.append(f"  {f}:{i}: {line.strip()[:100]}")
                                if len(results) >= 20:
                                    break
                    except Exception:
                        continue
                if len(results) >= 20:
                    break
            return f"Found {len(results)} matches:\n" + "\n".join(results) if results else f"No matches for '{query}'"
        except Exception as e:
            return f"Error searching: {e}"

    return [
        (READ_FILE_SCHEMA, read_file),
        (WRITE_FILE_SCHEMA, write_file),
        (LIST_DIR_SCHEMA, list_directory),
        (SEARCH_FILES_SCHEMA, search_files),
    ]
