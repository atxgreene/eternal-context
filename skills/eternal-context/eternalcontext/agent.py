"""EternalContext Agent — core orchestrator tying memory, models, and tools."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional
from uuid import uuid4

from .config import Config
from .memory.compressor import TurboQuantCompressor
from .memory.consolidator import MemoryConsolidator
from .memory.embeddings import EmbeddingEngine
from .memory.quality import QualityMonitor
from .memory.retriever import MemoryRetriever
from .memory.sdi import SDIContextBuilder
from .memory.store import MemoryStore
from .models.base import BaseModel, Message, ModelResponse, ToolSchema
from .models.hermes import HermesModel
from .router import ModelRouter
from .tools.executor import ToolExecutor
from .tools.registry import ToolRegistry

logger = logging.getLogger("eternalcontext")

SYSTEM_PROMPT = """\
You are EternalContext, a persistent AI assistant with infinite memory.
You remember everything from past conversations via your memory system.
You can use tools to recall, remember, or forget information.
Be helpful, concise, and accurate. When you recall relevant context, use it naturally.
If you don't know something, say so — don't fabricate.
"""

MAX_TOOL_LOOPS = 5


class EternalContextAgent:
    """The central agent that orchestrates memory, routing, and tool execution."""

    def __init__(self, config: Config):
        self.config = config
        self.session_id = str(uuid4())
        self.messages: list[Message] = []

        # Memory subsystem
        db_path = str(config.base_dir / config.memory.database_path)
        self.store = MemoryStore(db_path)
        self.embeddings = EmbeddingEngine(
            model_name=config.memory.embeddings.model,
            dimension=config.memory.embeddings.dimension,
        )
        self.compressor = TurboQuantCompressor(target_ratio=config.memory.tier2.compression_ratio)
        self.retriever: Optional[MemoryRetriever] = None
        self.sdi: Optional[SDIContextBuilder] = None
        self.consolidator: Optional[MemoryConsolidator] = None
        self.quality: Optional[QualityMonitor] = None

        # Model routing
        self.router: Optional[ModelRouter] = None
        self.model: Optional[BaseModel] = None  # Active model (set by router or directly)

        # Tools
        self.tool_registry = ToolRegistry()
        self.tool_executor: Optional[ToolExecutor] = None

    async def initialize(self):
        """Initialize all subsystems."""
        logger.info("Initializing EternalContext agent...")

        # Database
        await self.store.initialize()
        await self.store.create_session(self.session_id)

        # Retriever and SDI
        self.retriever = MemoryRetriever(self.store, self.embeddings)
        self.sdi = SDIContextBuilder(
            store=self.store,
            embeddings=self.embeddings,
            retriever=self.retriever,
            weights={
                "importance": self.config.sdi.weights.importance,
                "recency": self.config.sdi.weights.recency,
                "uniqueness": self.config.sdi.weights.uniqueness,
                "relevance": self.config.sdi.weights.relevance,
            },
        )

        # Consolidator and quality monitor
        self.consolidator = MemoryConsolidator(
            store=self.store,
            compressor=self.compressor,
            embeddings=self.embeddings,
            tier1_max_tokens=self.config.memory.tier1.max_tokens,
            tier2_max_tokens=self.config.memory.tier2.max_tokens,
            entropy_weight=self.config.memory.consolidation.entropy_weight,
            drift_weight=self.config.memory.consolidation.drift_weight,
            retrieval_weight=self.config.memory.consolidation.retrieval_weight,
        )
        self.quality = QualityMonitor(
            store=self.store,
            min_precision=self.config.memory.quality.min_precision,
            min_fidelity=self.config.memory.quality.min_fidelity,
            max_latency_ms=self.config.memory.quality.max_latency_ms,
        )

        # Model router — handles local/cloud routing
        self.router = ModelRouter(self.config.models)
        self.model = self.router.local_model  # Default active model reference

        # Tools
        self.tool_executor = ToolExecutor(
            self.tool_registry, timeout=self.config.tools.timeout_seconds
        )
        self._register_builtin_tools()

        # Embedding model warm-up (loads on first use)
        logger.info("Loading embedding model (first use may be slow)...")
        self.embeddings.encode_one("warmup")

        # Check model availability
        if await self.router.local_model.health_check():
            logger.info(f"Local model: {self.router.local_model.name()}")
        else:
            logger.warning(
                f"Hermes model '{self.config.models.local.model}' not available via Ollama. "
                f"Pull it with: ollama pull {self.config.models.local.model}"
            )
        for name, cloud_model in self.router.cloud_models.items():
            if await cloud_model.health_check():
                logger.info(f"Cloud model: {cloud_model.name()}")
            else:
                logger.info(f"Cloud model {name}: not configured (no API key)")

        logger.info(f"Session {self.session_id[:8]} started. Type 'exit' to quit.")

    def _register_builtin_tools(self):
        """Register built-in tools."""
        from .tools.builtin.memory_tools import create_memory_handlers

        for schema, handler in create_memory_handlers(self):
            self.tool_registry.register(schema, handler)

    async def process(self, user_input: str) -> str:
        """Process a user message through the full pipeline.

        Flow: embed → SDI context select → store → build prompt → generate → tool loop → store response
        """
        # 1. Embed the query
        query_embedding = self.embeddings.encode_one(user_input)

        # 2. SDI context selection
        context_entries = await self.sdi.select_context(
            query=user_input,
            query_embedding=query_embedding,
            budget_tokens=self.config.sdi.context_budget_tokens,
        )
        context_prompt = self.sdi.build_context_prompt(context_entries)

        # 3. Store user input in memory
        token_count = self.embeddings.estimate_tokens(user_input)
        importance = self._estimate_importance(user_input)
        await self.store.add_entry(
            content=user_input,
            role="user",
            importance=importance,
            embedding=query_embedding,
            token_count=token_count,
            session_id=self.session_id,
        )

        # 4. Build messages with context
        system_content = SYSTEM_PROMPT
        if context_prompt:
            system_content += f"\n\n{context_prompt}"

        messages = [Message(role="system", content=system_content)]
        # Include recent conversation turns (last 10)
        messages.extend(self.messages[-20:])
        messages.append(Message(role="user", content=user_input))

        # 5. Route to best model
        response = await self.router.route(user_input, messages, self.tool_registry.get_schemas())

        # 6. Tool call loop
        loop_count = 0
        while response.tool_calls and loop_count < MAX_TOOL_LOOPS:
            loop_count += 1
            # Execute tools
            results = await self.tool_executor.execute_all(response.tool_calls)

            # Add assistant message with tool calls to context
            messages.append(Message(
                role="assistant",
                content=response.text,
                tool_calls=response.tool_calls,
            ))

            # Add tool results
            for result in results:
                messages.append(Message(
                    role="tool",
                    content=result.output,
                    name=result.tool_name,
                ))

            # Re-generate with tool results
            response = await self.router.route(user_input, messages, self.tool_registry.get_schemas())

        # 7. Store assistant response
        if response.text:
            resp_embedding = self.embeddings.encode_one(response.text)
            resp_importance = self._estimate_importance(response.text)
            await self.store.add_entry(
                content=response.text,
                role="assistant",
                importance=resp_importance,
                embedding=resp_embedding,
                token_count=self.embeddings.estimate_tokens(response.text),
                session_id=self.session_id,
            )

        # 8. Update conversation history
        self.messages.append(Message(role="user", content=user_input))
        self.messages.append(Message(role="assistant", content=response.text))

        # 9. Run consolidation if needed
        await self.consolidator.maybe_consolidate()

        return response.text

    def _estimate_importance(self, text: str) -> float:
        """Heuristic importance scoring for a piece of text."""
        score = 0.5

        # Questions are important
        if "?" in text:
            score += 0.2

        # Action words indicate task-relevant content
        action_words = {"create", "fix", "update", "delete", "implement", "build",
                        "change", "add", "remove", "deploy", "configure", "remember"}
        lower = text.lower()
        if any(w in lower for w in action_words):
            score += 0.15

        # Longer content tends to be more substantive
        score += min(0.15, len(text) / 2000)

        # Capitalized words suggest entities/proper nouns
        words = text.split()
        cap_ratio = sum(1 for w in words if w and w[0].isupper()) / max(len(words), 1)
        score += cap_ratio * 0.1

        return min(1.0, score)

    async def get_memory_stats(self) -> str:
        """Return formatted memory statistics."""
        stats = await self.store.get_stats()
        return str(stats)

    async def get_health_report(self) -> str:
        """Return quality health report."""
        report = await self.quality.get_report()
        # Append routing stats
        report += f"\n\n  Router: local success rate {self.router.local_success_rate:.0%}"
        report += f"\n  Compression: {self.compressor.compression_ratio:.1f}x ratio"
        return report

    async def shutdown(self):
        """Clean shutdown — end session and close DB."""
        await self.store.end_session(self.session_id)
        await self.store.close()
        logger.info("Agent shut down.")
