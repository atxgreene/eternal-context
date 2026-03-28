"""Abstract model interface shared by all providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Message:
    role: str  # "system", "user", "assistant", "tool"
    content: str
    name: Optional[str] = None  # Tool name for tool messages
    tool_calls: Optional[list[ToolCall]] = None


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: Optional[str] = None


@dataclass
class ToolResult:
    tool_name: str
    output: str
    success: bool = True
    call_id: Optional[str] = None


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ToolSchema:
    name: str
    description: str
    parameters: dict  # JSON Schema
    required: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ModelResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    latency_ms: float = 0.0


class BaseModel(ABC):
    """Abstract interface for all model providers."""

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> ModelResponse:
        """Generate a response from the model."""
        ...

    async def generate_stream(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> AsyncIterator[str]:
        """Stream response tokens. Default: fallback to generate()."""
        response = await self.generate(messages, tools)
        yield response.text

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the model provider is available."""
        ...

    @abstractmethod
    def name(self) -> str:
        """Return the provider/model name."""
        ...
