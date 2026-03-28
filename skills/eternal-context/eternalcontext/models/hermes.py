"""Hermes 3 via Ollama — local inference with ChatML tool calling."""

from __future__ import annotations

import json
import re
import time
from typing import Optional

from collections.abc import AsyncIterator

from .base import BaseModel, Message, ModelResponse, ToolCall, ToolSchema, TokenUsage


# Regex to extract <tool_call>...</tool_call> blocks
TOOL_CALL_PATTERN = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


class HermesModel(BaseModel):
    """Hermes 3 running locally via Ollama."""

    def __init__(
        self,
        model: str = "hermes3:8b",
        host: str = "http://127.0.0.1:11434",
        timeout: int = 120,
        temperature: float = 0.7,
        max_tokens: int = 4096,
    ):
        self._model = model
        self._host = host
        self._timeout = timeout
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            import ollama
            self._client = ollama.AsyncClient(host=self._host, timeout=self._timeout)
        return self._client

    def name(self) -> str:
        return f"ollama/{self._model}"

    async def health_check(self) -> bool:
        """Ping Ollama to check if the model is available."""
        try:
            client = self._get_client()
            models = await client.list()
            available = [m.model for m in models.models] if hasattr(models, "models") else []
            # Check if our model (or a prefix match) is available
            return any(self._model in m for m in available)
        except Exception:
            return False

    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> ModelResponse:
        """Generate a response using Hermes 3 via Ollama."""
        start = time.perf_counter()
        client = self._get_client()

        # Build Ollama messages
        ollama_messages = self._build_messages(messages, tools)

        try:
            response = await client.chat(
                model=self._model,
                messages=ollama_messages,
                options={
                    "temperature": self._temperature,
                    "num_predict": self._max_tokens,
                },
            )
        except Exception as e:
            return ModelResponse(
                text=f"[Hermes error: {e}]",
                model=self.name(),
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # Extract text and tool calls
        raw_text = response.message.content or ""
        text, tool_calls = self._parse_response(raw_text)

        # Estimate token usage
        prompt_tokens = sum(len(m["content"]) // 4 for m in ollama_messages)
        completion_tokens = len(raw_text) // 4

        return ModelResponse(
            text=text,
            tool_calls=tool_calls,
            usage=TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
            model=self.name(),
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    async def generate_stream(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> AsyncIterator[str]:
        """Stream response tokens from Ollama."""
        client = self._get_client()
        ollama_messages = self._build_messages(messages, tools)

        try:
            accumulated = ""
            async for chunk in await client.chat(
                model=self._model,
                messages=ollama_messages,
                stream=True,
                options={
                    "temperature": self._temperature,
                    "num_predict": self._max_tokens,
                },
            ):
                delta = chunk.message.content or ""
                accumulated += delta
                # Don't yield tool call XML fragments mid-stream
                if "<tool_call>" not in accumulated:
                    yield delta
                elif "</tool_call>" in accumulated:
                    # Tool call complete — parse it but don't yield the XML
                    pass

            # After stream completes, check for tool calls in the full text
            # The agent handles tool calls via the non-streaming path
        except Exception as e:
            yield f"[Hermes stream error: {e}]"

    def _build_messages(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> list[dict]:
        """Convert messages to Ollama format, injecting tool schemas into system prompt."""
        ollama_msgs = []

        for msg in messages:
            content = msg.content

            # Inject tool definitions into the system message
            if msg.role == "system" and tools:
                tool_defs = json.dumps([t.to_dict() for t in tools], indent=2)
                content += (
                    "\n\nYou are a function calling AI model. You are provided with "
                    "function signatures within <tools></tools> XML tags. You may call "
                    "one or more functions to assist with the user query. Don't make "
                    "assumptions about what values to plug into functions.\n\n"
                    f"<tools>\n{tool_defs}\n</tools>\n\n"
                    "For each function call return a JSON object with function name and "
                    "arguments within <tool_call></tool_call> XML tags:\n"
                    "<tool_call>\n"
                    '{"name": "<function-name>", "arguments": {<args-dict>}}\n'
                    "</tool_call>"
                )

            # Map tool results to Ollama's expected format
            role = msg.role
            if role == "tool":
                # Wrap tool results for Hermes
                content = (
                    f"<tool_response>\n"
                    f'{{"name": "{msg.name}", "content": {json.dumps(content)}}}\n'
                    f"</tool_response>"
                )
                role = "user"  # Ollama doesn't have a "tool" role

            ollama_msgs.append({"role": role, "content": content})

        return ollama_msgs

    def _parse_response(self, raw_text: str) -> tuple[str, list[ToolCall]]:
        """Extract tool calls from the response and return clean text."""
        tool_calls: list[ToolCall] = []

        # Find all <tool_call> blocks
        matches = TOOL_CALL_PATTERN.findall(raw_text)
        for match in matches:
            try:
                data = json.loads(match)
                tool_calls.append(
                    ToolCall(
                        name=data.get("name", ""),
                        arguments=data.get("arguments", {}),
                    )
                )
            except json.JSONDecodeError:
                continue  # Skip malformed tool calls

        # Remove tool call tags from display text
        clean_text = TOOL_CALL_PATTERN.sub("", raw_text).strip()

        return clean_text, tool_calls
