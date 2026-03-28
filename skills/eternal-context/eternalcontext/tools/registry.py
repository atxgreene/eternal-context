"""Tool registry — register and look up tool schemas and handlers."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Coroutine, Optional

from ..models.base import ToolCall, ToolResult, ToolSchema


# Handler type: async function taking arguments dict, returning string
ToolHandler = Callable[[dict[str, Any]], Coroutine[Any, Any, str]]


class ToolRegistry:
    """Central registry for all available tools."""

    def __init__(self):
        self._tools: dict[str, ToolSchema] = {}
        self._handlers: dict[str, ToolHandler] = {}

    def register(self, schema: ToolSchema, handler: ToolHandler):
        """Register a tool with its schema and handler."""
        self._tools[schema.name] = schema
        self._handlers[schema.name] = handler

    def get_schemas(self) -> list[ToolSchema]:
        """Get all registered tool schemas for prompt injection."""
        return list(self._tools.values())

    def get_handler(self, name: str) -> Optional[ToolHandler]:
        """Look up a handler by tool name."""
        return self._handlers.get(name)

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())
