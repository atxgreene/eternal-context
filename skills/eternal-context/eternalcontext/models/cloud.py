"""Cloud model providers — Anthropic Claude and Google Gemini."""

from __future__ import annotations

import json
import os
import time
from typing import Optional

from .base import BaseModel, Message, ModelResponse, ToolCall, ToolSchema, TokenUsage


class AnthropicModel(BaseModel):
    """Anthropic Claude via the official SDK."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 8192,
        timeout: int = 180,
    ):
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic(
                timeout=self._timeout,
            )
        return self._client

    def name(self) -> str:
        return f"anthropic/{self._model}"

    async def health_check(self) -> bool:
        try:
            key = os.environ.get("ANTHROPIC_API_KEY", "")
            return len(key) > 10
        except Exception:
            return False

    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> ModelResponse:
        start = time.perf_counter()

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return ModelResponse(
                text="[Anthropic error: ANTHROPIC_API_KEY not set]",
                model=self.name(),
                latency_ms=0,
            )

        client = self._get_client()

        # Separate system message from conversation
        system_content = ""
        conv_messages = []
        for msg in messages:
            if msg.role == "system":
                system_content += msg.content + "\n"
            elif msg.role == "tool":
                # Anthropic uses tool_result blocks
                conv_messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": msg.name or "tool",
                            "content": msg.content,
                        }
                    ],
                })
            else:
                conv_messages.append({
                    "role": msg.role,
                    "content": msg.content,
                })

        # Build tool definitions
        anthropic_tools = []
        if tools:
            for t in tools:
                anthropic_tools.append({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                })

        try:
            kwargs = {
                "model": self._model,
                "max_tokens": self._max_tokens,
                "messages": conv_messages,
            }
            if system_content.strip():
                kwargs["system"] = system_content.strip()
            if anthropic_tools:
                kwargs["tools"] = anthropic_tools

            response = await client.messages.create(**kwargs)
        except Exception as e:
            return ModelResponse(
                text=f"[Anthropic error: {e}]",
                model=self.name(),
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        # Parse response
        text_parts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(
                    name=block.name,
                    arguments=block.input,
                    id=block.id,
                ))

        return ModelResponse(
            text="\n".join(text_parts),
            tool_calls=tool_calls,
            usage=TokenUsage(
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
            ),
            model=self.name(),
            latency_ms=(time.perf_counter() - start) * 1000,
        )


class GeminiModel(BaseModel):
    """Google Gemini via the generativeai SDK."""

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        max_tokens: int = 8192,
        timeout: int = 120,
    ):
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._client = None

    def _get_client(self):
        if self._client is None:
            import google.generativeai as genai
            api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if api_key:
                genai.configure(api_key=api_key)
            self._client = genai.GenerativeModel(self._model)
        return self._client

    def name(self) -> str:
        return f"gemini/{self._model}"

    async def health_check(self) -> bool:
        try:
            gkey = os.environ.get("GOOGLE_API_KEY", "")
            gemkey = os.environ.get("GEMINI_API_KEY", "")
            return len(gkey) > 10 or len(gemkey) > 10
        except Exception:
            return False

    async def generate(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> ModelResponse:
        start = time.perf_counter()

        # Build a single prompt from messages (Gemini's simpler interface)
        parts = []
        for msg in messages:
            prefix = {"system": "System", "user": "User", "assistant": "Assistant", "tool": "Tool"}.get(msg.role, msg.role)
            parts.append(f"{prefix}: {msg.content}")
        prompt = "\n\n".join(parts)

        try:
            import asyncio
            client = self._get_client()
            # Gemini SDK is sync — run in executor
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: client.generate_content(
                    prompt,
                    generation_config={"max_output_tokens": self._max_tokens},
                ),
            )
            text = response.text or ""
        except Exception as e:
            return ModelResponse(
                text=f"[Gemini error: {e}]",
                model=self.name(),
                latency_ms=(time.perf_counter() - start) * 1000,
            )

        return ModelResponse(
            text=text,
            usage=TokenUsage(
                prompt_tokens=len(prompt) // 4,
                completion_tokens=len(text) // 4,
            ),
            model=self.name(),
            latency_ms=(time.perf_counter() - start) * 1000,
        )
