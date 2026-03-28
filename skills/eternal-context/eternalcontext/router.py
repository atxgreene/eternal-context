"""Model router — routes between local Hermes and cloud providers."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Optional

from .config import ModelsConfig
from .models.base import BaseModel, Message, ModelResponse, ToolSchema
from .models.cloud import AnthropicModel, GeminiModel
from .models.hermes import HermesModel

logger = logging.getLogger("eternalcontext.router")

# Keywords that suggest complex reasoning
COMPLEX_KEYWORDS = {
    "analyze", "compare", "contrast", "design", "architect", "explain why",
    "evaluate", "synthesize", "critique", "review", "refactor", "debug",
    "optimize", "implement", "write code", "generate code", "plan",
    "think deeply", "step by step", "reason through",
}


class ModelRouter:
    """Routes requests between local and cloud models based on complexity."""

    def __init__(self, config: ModelsConfig):
        self.config = config
        self.complexity_threshold = config.routing.complexity_threshold

        # Initialize models
        lc = config.local
        self.local_model = HermesModel(
            model=lc.model,
            host=lc.host,
            timeout=lc.timeout_seconds,
            temperature=lc.temperature,
            max_tokens=lc.max_tokens,
        )

        self.cloud_models: dict[str, BaseModel] = {}
        for provider_name in config.routing.fallback_chain:
            if provider_name == "anthropic" and "anthropic" in config.cloud:
                pc = config.cloud["anthropic"]
                self.cloud_models["anthropic"] = AnthropicModel(
                    model=pc.model,
                    max_tokens=pc.max_tokens,
                    timeout=pc.timeout_seconds,
                )
            elif provider_name == "gemini" and "gemini" in config.cloud:
                pc = config.cloud["gemini"]
                self.cloud_models["gemini"] = GeminiModel(
                    model=pc.model,
                    max_tokens=pc.max_tokens,
                    timeout=pc.timeout_seconds,
                )

        # Track success rates for adaptive routing
        self._local_successes = 0
        self._local_attempts = 0

    def estimate_complexity(self, query: str, message_count: int = 0) -> float:
        """Estimate query complexity (0.0 = trivial, 1.0 = very complex)."""
        score = 0.0
        lower = query.lower()

        # Length factor
        score += min(0.3, len(query) / 2000)

        # Complex keyword presence
        for kw in COMPLEX_KEYWORDS:
            if kw in lower:
                score += 0.2
                break

        # Multi-sentence queries are more complex
        sentences = query.count(".") + query.count("?") + query.count("!")
        if sentences > 2:
            score += 0.15

        # Long conversation context increases complexity
        if message_count > 10:
            score += 0.1

        # Code-related queries
        if any(w in lower for w in ("```", "function", "class ", "def ", "import ")):
            score += 0.15

        return min(1.0, score)

    async def route(
        self,
        query: str,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> ModelResponse:
        """Route to the best model for this query."""
        complexity = self.estimate_complexity(query, len(messages))

        # Try local first if complexity is below threshold
        if complexity < self.complexity_threshold:
            self._local_attempts += 1

            if await self.local_model.health_check():
                response = await self.local_model.generate(messages, tools)

                # Check for obvious failures
                if not self._is_failed_response(response):
                    self._local_successes += 1
                    logger.debug(
                        f"Local model handled (complexity={complexity:.2f}, "
                        f"latency={response.latency_ms:.0f}ms)"
                    )
                    return response

                logger.info(
                    f"Local model response unsatisfactory, falling back to cloud"
                )
            else:
                logger.info("Local model unavailable, routing to cloud")

        # Cloud fallback
        for provider_name in self.config.routing.fallback_chain:
            model = self.cloud_models.get(provider_name)
            if model is None:
                continue

            if not await model.health_check():
                logger.debug(f"{provider_name} not available, trying next")
                continue

            logger.info(f"Routing to {provider_name} (complexity={complexity:.2f})")
            response = await model.generate(messages, tools)

            if not self._is_failed_response(response):
                return response

        # Last resort: try local even if complexity is high
        if await self.local_model.health_check():
            logger.warning("All cloud providers failed, falling back to local")
            return await self.local_model.generate(messages, tools)

        # Build helpful error message
        hints = []
        if not await self.local_model.health_check():
            hints.append(f"  - Ollama: pull the model with `ollama pull {self.config.local.model}`")
        for name in self.config.routing.fallback_chain:
            model = self.cloud_models.get(name)
            if model and not await model.health_check():
                env_var = "ANTHROPIC_API_KEY" if name == "anthropic" else "GOOGLE_API_KEY"
                hints.append(f"  - {name}: set {env_var} environment variable")
        hint_text = "\n".join(hints) if hints else "  (unknown issue)"

        return ModelResponse(
            text=f"[Error: No available model providers]\nFix one of:\n{hint_text}",
            model="none",
        )

    def _is_failed_response(self, response: ModelResponse) -> bool:
        """Heuristic check for a clearly failed response."""
        if not response.text and not response.tool_calls:
            return True
        if response.text.startswith("[Hermes error:") or response.text.startswith("[Anthropic error:"):
            return True
        if response.text.startswith("[Gemini error:"):
            return True
        return False

    async def route_stream(
        self,
        query: str,
        messages: list[Message],
        tools: Optional[list[ToolSchema]] = None,
    ) -> AsyncIterator[str]:
        """Route to best model and stream the response."""
        complexity = self.estimate_complexity(query, len(messages))

        # Try local first for simple queries
        if complexity < self.complexity_threshold and await self.local_model.health_check():
            async for chunk in self.local_model.generate_stream(messages, tools):
                yield chunk
            return

        # Cloud fallback (streaming not always supported — use non-streaming)
        response = await self.route(query, messages, tools)
        yield response.text

    @property
    def local_success_rate(self) -> float:
        if self._local_attempts == 0:
            return 1.0
        return self._local_successes / self._local_attempts
