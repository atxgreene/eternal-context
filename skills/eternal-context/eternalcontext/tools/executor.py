"""Tool executor — validates and runs tool calls with timeout."""

from __future__ import annotations

import asyncio
import traceback
from typing import Optional

from ..models.base import ToolCall, ToolResult
from .registry import ToolRegistry


class ToolExecutor:
    """Executes tool calls from model responses."""

    def __init__(self, registry: ToolRegistry, timeout: int = 30):
        self.registry = registry
        self.timeout = timeout

    async def execute(self, tool_call: ToolCall) -> ToolResult:
        """Execute a single tool call. Returns a ToolResult."""
        handler = self.registry.get_handler(tool_call.name)
        if handler is None:
            return ToolResult(
                tool_name=tool_call.name,
                output=f"Error: Unknown tool '{tool_call.name}'. Available: {self.registry.tool_names}",
                success=False,
                call_id=tool_call.id,
            )

        try:
            result = await asyncio.wait_for(
                handler(tool_call.arguments),
                timeout=self.timeout,
            )
            return ToolResult(
                tool_name=tool_call.name,
                output=str(result),
                success=True,
                call_id=tool_call.id,
            )
        except asyncio.TimeoutError:
            return ToolResult(
                tool_name=tool_call.name,
                output=f"Error: Tool '{tool_call.name}' timed out after {self.timeout}s",
                success=False,
                call_id=tool_call.id,
            )
        except Exception as e:
            return ToolResult(
                tool_name=tool_call.name,
                output=f"Error executing '{tool_call.name}': {e}\n{traceback.format_exc()}",
                success=False,
                call_id=tool_call.id,
            )

    async def execute_all(self, tool_calls: list[ToolCall]) -> list[ToolResult]:
        """Execute multiple tool calls sequentially."""
        results = []
        for tc in tool_calls:
            result = await self.execute(tc)
            results.append(result)
        return results
