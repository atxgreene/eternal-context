"""Parse Hermes 3 XML tool call responses."""

from __future__ import annotations

import json
import re

from ..models.base import ToolCall

TOOL_CALL_PATTERN = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


def parse_tool_calls(response_text: str) -> tuple[str, list[ToolCall]]:
    """Extract tool calls from <tool_call>...</tool_call> XML tags.

    Returns (clean_text, list_of_tool_calls).
    """
    tool_calls: list[ToolCall] = []
    for match in TOOL_CALL_PATTERN.findall(response_text):
        try:
            data = json.loads(match)
            tool_calls.append(
                ToolCall(
                    name=data.get("name", ""),
                    arguments=data.get("arguments", {}),
                )
            )
        except json.JSONDecodeError:
            continue

    clean_text = TOOL_CALL_PATTERN.sub("", response_text).strip()
    return clean_text, tool_calls


def format_tool_result(name: str, content: str) -> str:
    """Format a tool result for feeding back to Hermes."""
    return (
        f"<tool_response>\n"
        f'{{"name": "{name}", "content": {json.dumps(content)}}}\n'
        f"</tool_response>"
    )
