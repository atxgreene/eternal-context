"""Mnemosyne Agent — near-sentient hybrid AI with infinite persistent memory."""

from __future__ import annotations

import logging
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Optional
from uuid import uuid4

from .config import Config
from .memory.compressor import TurboQuantCompressor
from .memory.consolidator import MemoryConsolidator
from .memory.embeddings import EmbeddingEngine
from .memory.quality import QualityMonitor
from .memory.retriever import MemoryRetriever
from .memory.sdi import SDIContextBuilder, SDIScore
from .memory.store import MemoryStore
from .models.base import BaseModel, Message, ModelResponse, ToolSchema
from .emotional import EmotionalIntelligence
from .goals import GoalTracker
from .identity import IdentityManager
from .memory.corrections import CorrectionLearner
from .memory.knowledge_graph import KnowledgeGraph
from .memory.tagger import AutoTagger
from .router import ModelRouter
from .safety import SafetyGuard, SafetyConfig, SafetyLevel
from .traces import DecisionTracer
from .tools.executor import ToolExecutor
from .tools.registry import ToolRegistry

logger = logging.getLogger("mnemosyne")

SYSTEM_PROMPT = """\
You are Mnemosyne, a persistent AI assistant with infinite memory.
You remember everything — past conversations, user preferences, facts, and context.
You wake up each session with memories from previous sessions intact.
You can use tools to recall, remember, or forget information.
Be helpful, concise, and accurate. Weave recalled context naturally into your responses.
If you don't know something, say so — don't fabricate.
"""

MAX_TOOL_LOOPS = 5


class MnemosyneAgent:
    """The central agent — orchestrates memory, routing, tools, learning, and persistence."""

    def __init__(self, config: Config):
        self.config = config
        self.session_id = str(uuid4())
        self.messages: list[Message] = []
        self._turn_count = 0
        self._session_context = ""
        self._last_context_entry_ids: list[int] = []
        self._last_sdi_scores: list[SDIScore] = []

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

        # Tools
        self.tool_registry = ToolRegistry()
        self.tool_executor: Optional[ToolExecutor] = None

        # Identity, Safety, and Traces
        self.identity: Optional[IdentityManager] = None
        self.safety: Optional[SafetyGuard] = None
        self.tracer: Optional[DecisionTracer] = None

        # Phase 2: Learning subsystems (initialized in initialize())
        self.reflector = None  # ReflectionEngine
        self.feedback = None   # FeedbackCalibrator
        self.extractor = None  # MemoryExtractor

        # Phase 3: Intelligence subsystems
        self.deduplicator = None  # MemoryDeduplicator

        # Phase 4: Persistence subsystems
        self.heartbeat = None     # HeartbeatManager
        self.forgetting = None    # ForgettingCurve
        self.task_classifier = None  # TaskScopeClassifier
        self.validator = None     # ValidationGate

        # Skill auto-learning
        self.skill_learner = None  # SkillLearner

        # Knowledge graph, emotional intelligence, goals, corrections, tagging
        self.knowledge_graph: Optional[KnowledgeGraph] = None
        self.emotional: Optional[EmotionalIntelligence] = None
        self.goals: Optional[GoalTracker] = None
        self.corrections: Optional[CorrectionLearner] = None
        self.tagger: Optional[AutoTagger] = None

        # Phase 5: Transcendence subsystems
        self.predictor = None  # PredictiveRetriever

        # Obsidian vault sync
        self.obsidian_sync = None  # ObsidianSync
        self._obsidian_watcher = None  # ObsidianWatcherPlugin

    async def initialize(self):
        """Initialize all subsystems."""
        logger.info("Initializing Mnemosyne agent...")

        # Database (includes schema migrations)
        await self.store.initialize()
        await self.store.create_session(self.session_id)

        # Core memory subsystems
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
        self.consolidator = MemoryConsolidator(
            store=self.store,
            compressor=self.compressor,
            embeddings=self.embeddings,
            tier1_max_tokens=self.config.memory.tier1.max_tokens,
            tier2_max_tokens=self.config.memory.tier2.max_tokens,
        )
        self.quality = QualityMonitor(
            store=self.store,
            min_precision=self.config.memory.quality.min_precision,
            min_fidelity=self.config.memory.quality.min_fidelity,
            max_latency_ms=self.config.memory.quality.max_latency_ms,
        )

        # Model router
        self.router = ModelRouter(self.config.models)

        # Tools
        self.tool_executor = ToolExecutor(
            self.tool_registry, timeout=self.config.tools.timeout_seconds
        )
        self._register_builtin_tools()

        # Identity system
        self.identity = IdentityManager(self.store, self.embeddings)
        await self.identity.initialize()
        user_name = getattr(self.config, '_user_name', None)
        if user_name and not self.identity.user.name:
            self.identity.user.name = user_name
            await self.identity.save()

        # Safety system
        try:
            safety_level = SafetyLevel(self.config.mnemosyne.safety.level)
        except (ValueError, AttributeError):
            safety_level = SafetyLevel.STANDARD
        safety_config = SafetyConfig(
            level=safety_level,
            detect_injections=self.config.mnemosyne.safety.detect_injections,
            detect_sensitive_data=self.config.mnemosyne.safety.detect_sensitive_data,
            max_tool_calls_per_turn=self.config.mnemosyne.safety.max_tool_calls_per_turn,
            rate_limit_per_minute=self.config.mnemosyne.safety.rate_limit_per_minute,
        )
        self.safety = SafetyGuard(self.store, safety_config)
        await self.safety.initialize()
        logger.info(f"Safety: {safety_level.value} mode")

        # Decision trace layer
        self.tracer = DecisionTracer(self.store, self.session_id)
        await self.tracer.initialize()

        # Plugin system
        from .plugins import PluginManager
        plugins_dir = self.config.base_dir / "plugins"
        self.plugin_manager = PluginManager(plugins_dir)
        loaded = self.plugin_manager.discover_and_load(self.tool_registry)
        if loaded:
            logger.info(f"Loaded {loaded} plugins")

        # User manager
        from .users import UserManager
        self.user_manager = UserManager(self.store)
        await self.user_manager.initialize()

        # Embedding model warm-up
        logger.info("Loading embedding model (first use may be slow)...")
        self.embeddings.encode_one("warmup")

        # --- Phase 1: Session continuity ---
        mn = self.config.mnemosyne
        if mn.session_continuity.enabled:
            self._session_context = await self._load_session_memories()
            if self._session_context:
                logger.info("Loaded memories from previous sessions")

        # Apply recency decay on startup
        if mn.recency_decay.enabled:
            await self.store.apply_recency_decay(mn.recency_decay.lambda_)

        # --- Phase 2: Learning subsystems ---
        if mn.reflection.enabled:
            from .memory.reflection import ReflectionEngine
            self.reflector = ReflectionEngine(
                store=self.store, embeddings=self.embeddings,
                model=self.router.local_model,
                interval_turns=mn.reflection.interval_turns,
            )
        if mn.feedback.enabled:
            from .memory.feedback import FeedbackCalibrator
            self.feedback = FeedbackCalibrator(
                store=self.store,
                boost_delta=mn.feedback.boost_delta,
                penalty_delta=mn.feedback.penalty_delta,
            )
        if mn.extraction.enabled:
            from .memory.extractor import MemoryExtractor
            self.extractor = MemoryExtractor(
                store=self.store, embeddings=self.embeddings,
            )

        # --- Phase 3: Intelligence ---
        if mn.dual_retrieval.enabled:
            from .memory.sparse import BM25Index
            bm25 = BM25Index()
            await bm25.build_from_store(self.store)
            self.retriever.bm25 = bm25
            self.retriever.bm25_weight = mn.dual_retrieval.bm25_weight
            logger.info("BM25 index built")

        if mn.deduplication.enabled and mn.deduplication.run_on_startup:
            from .memory.dedup import MemoryDeduplicator
            self.deduplicator = MemoryDeduplicator(
                store=self.store, embeddings=self.embeddings,
                threshold=mn.deduplication.threshold,
            )
            merged = await self.deduplicator.deduplicate()
            if merged > 0:
                logger.info(f"Deduplicated {merged} memory entries on startup")

        if mn.tool_discovery.enabled:
            from .tools.discovery import ToolDiscovery
            skills_dir = self.config.base_dir / mn.tool_discovery.skills_dir
            if skills_dir.exists():
                discovery = ToolDiscovery(skills_dir)
                discovered = discovery.scan()
                discovery.register_all(self.tool_registry)
                if discovered:
                    logger.info(f"Auto-discovered {len(discovered)} skills as tools")

        # Skill auto-learning
        from .memory.skill_learner import SkillLearner
        self.skill_learner = SkillLearner(store=self.store)

        # --- Phase 4: Persistence ---
        if mn.heartbeat.enabled:
            from .heartbeat import HeartbeatManager
            self.heartbeat = HeartbeatManager(self.store)
            pending = await self.heartbeat.get_pending_tasks()
            if pending:
                logger.info(f"{len(pending)} pending tasks from previous sessions")

        if mn.forgetting.enabled:
            from .memory.forgetting import ForgettingCurve
            self.forgetting = ForgettingCurve(
                store=self.store,
                base_half_life_hours=mn.forgetting.base_half_life_hours,
                access_boost_factor=mn.forgetting.access_boost_factor,
            )

        if mn.task_scope.enabled:
            from .memory.scoped import TaskScopeClassifier
            self.task_classifier = TaskScopeClassifier()

        if mn.validation.enabled:
            from .memory.validation import ValidationGate
            self.validator = ValidationGate(model=self.router.local_model)

        # --- Phase 5: Transcendence ---
        if mn.predictive.enabled:
            from .memory.predictive import PredictiveRetriever
            self.predictor = PredictiveRetriever(
                embeddings=self.embeddings,
                momentum_window=mn.predictive.momentum_window,
                momentum_weight=mn.predictive.momentum_weight,
            )

        # Check model availability
        if await self.router.local_model.health_check():
            logger.info(f"Local model: {self.router.local_model.name()}")
        else:
            logger.warning(
                f"Model '{self.config.models.local.model}' not available. "
                f"Pull with: ollama pull {self.config.models.local.model}"
            )
        for name, cloud_model in self.router.cloud_models.items():
            if await cloud_model.health_check():
                logger.info(f"Cloud model: {cloud_model.name()}")
            else:
                logger.info(f"Cloud model {name}: not configured")

        # Scheduler for background maintenance
        from .scheduler import Scheduler
        self.scheduler = Scheduler()

        # Register maintenance tasks
        if mn.recency_decay.enabled:
            self.scheduler.register(
                "recency_decay",
                lambda: self.store.apply_recency_decay(mn.recency_decay.lambda_),
                interval_seconds=300,  # Every 5 minutes
            )
        if mn.deduplication.enabled and self.deduplicator:
            self.scheduler.register(
                "dedup",
                lambda: self.deduplicator.deduplicate(),
                interval_seconds=3600,  # Every hour
            )
        if self.forgetting:
            self.scheduler.register(
                "forgetting",
                lambda: self.forgetting.apply_forgetting(),
                interval_seconds=1800,  # Every 30 minutes
            )

        await self.scheduler.start()

        # Knowledge graph
        self.knowledge_graph = KnowledgeGraph(self.store)
        await self.knowledge_graph.initialize()

        # Emotional intelligence
        self.emotional = EmotionalIntelligence()

        # Goal tracker
        self.goals = GoalTracker(self.store)
        await self.goals.initialize()

        # Correction learner
        self.corrections = CorrectionLearner(self.store, self.embeddings)
        await self.corrections.initialize()

        # Auto-tagger
        self.tagger = AutoTagger(self.store)
        await self.tagger.initialize()

        # --- Obsidian Vault Sync ---
        if self.config.obsidian.enabled:
            await self._init_obsidian()

        logger.info(f"Session {self.session_id[:8]} started. Type 'exit' to quit.")
        logger.info(f"Tools: {len(self.tool_registry.tool_names)} registered")

    def _register_builtin_tools(self):
        """Register built-in tools."""
        from .tools.builtin.memory_tools import create_memory_handlers
        for schema, handler in create_memory_handlers(self):
            self.tool_registry.register(schema, handler)

        # Code audit tool
        from .tools.builtin.code_audit import create_audit_handler
        audit_schema, audit_handler = create_audit_handler()
        self.tool_registry.register(audit_schema, audit_handler)

        # File tools
        from .tools.builtin.file_tools import create_file_handlers
        for schema, handler in create_file_handlers():
            self.tool_registry.register(schema, handler)

        # System tools (shell, web fetch, system info)
        from .tools.builtin.system_tools import create_system_handlers
        for schema, handler in create_system_handlers():
            self.tool_registry.register(schema, handler)

        # Obsidian vault tools
        from .tools.builtin.obsidian_tools import create_obsidian_handlers
        for schema, handler in create_obsidian_handlers(self):
            self.tool_registry.register(schema, handler)

    # --- Obsidian Vault Sync ---

    async def _init_obsidian(self):
        """Initialize the Obsidian vault sync subsystem."""
        from .obsidian_sync import ObsidianSync
        from pathlib import Path

        obs = self.config.obsidian
        vault_path = obs.vault_path

        # Auto-detect if not configured
        if not vault_path:
            detected = ObsidianSync.detect_vault_path()
            if detected:
                vault_path = str(detected)
                logger.info(f"Auto-detected Obsidian vault: {vault_path}")
            else:
                logger.info("No Obsidian vault detected; sync disabled")
                return

        vp = Path(vault_path)
        if not vp.exists():
            logger.warning(f"Obsidian vault path does not exist: {vault_path}")
            return

        self.obsidian_sync = ObsidianSync(self, vp, subfolder=obs.subfolder)

        # Register periodic sync with scheduler
        if hasattr(self, 'scheduler') and self.scheduler and obs.sync_interval > 0:
            self.scheduler.register(
                "obsidian_sync",
                lambda: self.obsidian_sync.full_sync(),
                interval_seconds=obs.sync_interval,
            )

        # Start file watcher if enabled
        if obs.watch_inbox or obs.import_tagged:
            try:
                from plugins.obsidian_watcher import ObsidianWatcherPlugin
                self._obsidian_watcher = ObsidianWatcherPlugin()
                started = await self._obsidian_watcher.start(
                    sync=self.obsidian_sync,
                    tag=obs.tag,
                    subfolder=obs.subfolder,
                    watch_inbox=obs.watch_inbox,
                    import_tagged=obs.import_tagged,
                )
                if not started:
                    self._obsidian_watcher = None
            except ImportError:
                logger.debug("watchdog not available; file watcher disabled")
            except Exception as exc:
                logger.warning(f"Obsidian watcher failed to start: {exc}")

        logger.info(f"Obsidian sync initialized: {vault_path}")

    async def _obsidian_post_session(self, summary: str):
        """Export session summary to Obsidian if auto-export is enabled."""
        if not self.obsidian_sync or not self.config.obsidian.auto_export_sessions:
            return
        try:
            highlights = []
            for msg in self.messages[-10:]:
                if msg.role == "user" and len(msg.content) > 20:
                    highlights.append(msg.content[:120])
            await self.obsidian_sync.export_session(
                self.session_id, summary, highlights[:5]
            )
        except Exception as exc:
            logger.debug(f"Obsidian session export failed: {exc}")

    async def _obsidian_export_if_enabled(self, what: str):
        """Conditionally re-export a specific Obsidian file after an update."""
        if not self.obsidian_sync:
            return
        obs = self.config.obsidian
        try:
            if what == "knowledge_graph" and obs.auto_export_knowledge_graph:
                await self.obsidian_sync._export_knowledge_graph()
            elif what == "goals" and obs.auto_export_goals:
                await self.obsidian_sync._export_goals()
            elif what == "daily_notes" and obs.auto_export_daily_notes:
                await self.obsidian_sync._export_daily_note()
        except Exception as exc:
            logger.debug(f"Obsidian export ({what}) failed: {exc}")

    # --- Session Continuity (Phase 1) ---

    async def _load_session_memories(self) -> str:
        """Load summaries from recent sessions for wake-up context."""
        sessions = await self.store.get_recent_sessions(
            limit=self.config.mnemosyne.session_continuity.sessions_to_load
        )
        if not sessions:
            return ""

        lines = ["[Previous session memories]"]
        for s in sessions:
            if s.get("summary"):
                lines.append(f"[Session {s['started_at'][:10]}] {s['summary'][:300]}")
        lines.append("[End previous sessions]")
        return "\n".join(lines) if len(lines) > 2 else ""

    async def _generate_session_summary(self) -> str:
        """Generate a summary of the current session using the LLM."""
        if not self.messages:
            return ""
        # Build a condensed transcript
        transcript_parts = []
        for msg in self.messages[-20:]:  # Last 10 turns
            transcript_parts.append(f"{msg.role}: {msg.content[:200]}")
        transcript = "\n".join(transcript_parts)

        try:
            summary_prompt = [
                Message(role="system", content="Summarize this conversation in 2-3 sentences. Focus on key topics, decisions, and facts learned."),
                Message(role="user", content=transcript),
            ]
            response = await self.router.route("summarize", summary_prompt)
            return response.text[:500]
        except Exception as e:
            logger.debug(f"Could not generate session summary: {e}")
            # Fallback: first and last messages
            first = self.messages[0].content[:100] if self.messages else ""
            return f"Session with {len(self.messages)//2} turns. Started with: {first}"

    # --- Core Processing ---

    async def process(self, user_input: str) -> str:
        """Process a user message through the full Mnemosyne pipeline.

        Every decision is recorded as an immutable trace event.
        """
        self._turn_count += 1
        trace = self.tracer.begin_turn(self._turn_count) if self.tracer else None

        # --- INPUT PHASE ---
        if trace:
            trace.start_phase()
            trace.record("input", "user_message", {
                "length": len(user_input),
                "tokens_est": len(user_input) // 4,
                "turn": self._turn_count,
            })

        # Safety: check input
        if self.safety:
            self.safety.reset_turn_counter()
            if trace:
                trace.start_phase()
            safety_check = await self.safety.check_input(user_input)
            if trace:
                trace.record("safety_check", "safety_result", {
                    "passed": safety_check.passed,
                    "blocked": safety_check.blocked,
                    "risk_level": safety_check.risk_level,
                    "issues": safety_check.issues,
                })
            if safety_check.blocked:
                if trace:
                    await trace.commit()
                return f"[Safety] Input blocked: {'; '.join(safety_check.issues)}"
            if safety_check.sanitized_content:
                user_input = safety_check.sanitized_content

        # 1. Embed the query
        if trace:
            trace.start_phase()
        query_embedding = self.embeddings.encode_one(user_input)

        # Phase 5: Update predictive momentum
        has_momentum = False
        if self.predictor:
            self.predictor.update(query_embedding)
            query_embedding = self.predictor.predict_query_embedding(query_embedding)
            has_momentum = self.predictor.compute_momentum() is not None
        if trace:
            trace.record("embedding", "query_embedded", {
                "dimension": len(query_embedding),
                "predictive_momentum": has_momentum,
            })

        # 2. SDI context selection (with task-scoped weights if enabled)
        if trace:
            trace.start_phase()
        weight_overrides = None
        task_type_name = "general"
        if self.task_classifier:
            task_type = self.task_classifier.classify(user_input, self.messages)
            task_type_name = task_type.value
            weight_overrides = self.task_classifier.get_memory_filter(task_type)

        context_entries = await self.sdi.select_context(
            query=user_input,
            query_embedding=query_embedding,
            budget_tokens=self.config.sdi.context_budget_tokens,
            weight_overrides=weight_overrides,
        )
        context_prompt = self.sdi.build_context_prompt(context_entries)
        self._last_context_entry_ids = [e.id for e in context_entries if e.id > 0]

        if trace:
            trace.record("context_selection", "sdi_scores", {
                "task_type": task_type_name,
                "weight_overrides": weight_overrides,
                "entries_selected": len(context_entries),
                "total_tokens": sum(e.token_count for e in context_entries),
                "entries": [
                    {
                        "id": e.id, "tier": e.tier,
                        "importance": round(e.importance, 3),
                        "relevance": round(getattr(e, 'relevance', 0), 3),
                        "content": e.content[:60],
                    }
                    for e in context_entries[:10]
                ],
            })

        # 3. Store user input in memory
        token_count = self.embeddings.estimate_tokens(user_input)
        importance = self._estimate_importance(user_input)
        await self.store.add_entry(
            content=user_input, role="user", importance=importance,
            embedding=self.embeddings.encode_one(user_input),
            token_count=token_count, session_id=self.session_id,
        )

        # 4. Build messages with context + identity
        if trace:
            trace.start_phase()
        system_content = SYSTEM_PROMPT
        identity_injected = False
        if self.identity:
            identity_ctx = self.identity.build_identity_context()
            if identity_ctx:
                system_content += f"\n\n{identity_ctx}"
                identity_injected = True
        if self._session_context:
            system_content += f"\n\n{self._session_context}"
        if context_prompt:
            system_content += f"\n\n{context_prompt}"

        # Emotional tone adaptation
        mood_reading = None
        if self.emotional:
            mood_reading = self.emotional.detect_mood(user_input)
            tone = self.emotional.build_tone_instruction(mood_reading)
            if tone:
                system_content += f"\n{tone}"

        # Correction rules injection
        if self.corrections:
            correction_ctx = await self.corrections.build_correction_context()
            if correction_ctx:
                system_content += f"\n\n{correction_ctx}"

        # Goal awareness
        if self.goals:
            goal_prompt = await self.goals.get_check_in_prompt()
            if goal_prompt:
                system_content += f"\n\n[{goal_prompt}]"

        if trace and identity_injected:
            trace.record("identity", "identity_context", {
                "user_name": self.identity.user.name if self.identity else "",
                "user_role": self.identity.user.role if self.identity else "",
                "projects": self.identity.user.projects[:3] if self.identity else [],
            })

        messages = [Message(role="system", content=system_content)]
        messages.extend(self.messages[-20:])
        messages.append(Message(role="user", content=user_input))

        # 5. Route to best model
        if trace:
            trace.start_phase()
        complexity = self.router.estimate_complexity(user_input, len(messages))
        response = await self.router.route(user_input, messages, self.tool_registry.get_schemas())
        if trace:
            trace.record("routing", "model_selected", {
                "model": response.model,
                "complexity": round(complexity, 3),
                "threshold": self.router.complexity_threshold,
                "reason": "local" if complexity < self.router.complexity_threshold else "cloud_fallback",
                "latency_ms": round(response.latency_ms, 1),
                "tokens_used": response.usage.total,
            })

        # 6. Tool call loop
        loop_count = 0
        while response.tool_calls and loop_count < MAX_TOOL_LOOPS:
            loop_count += 1
            if trace:
                trace.start_phase()
            results = await self.tool_executor.execute_all(response.tool_calls)
            for tc, result in zip(response.tool_calls, results):
                if trace:
                    trace.record("tool_call", "tool_executed", {
                        "tool": tc.name,
                        "args_keys": list(tc.arguments.keys()),
                        "success": result.success,
                        "result": result.output[:200],
                    })
            messages.append(Message(role="assistant", content=response.text, tool_calls=response.tool_calls))
            for result in results:
                messages.append(Message(role="tool", content=result.output, name=result.tool_name))
            response = await self.router.route(user_input, messages, self.tool_registry.get_schemas())

        # Phase 4: Validation gate
        if self.validator and response.text:
            if trace:
                trace.start_phase()
            from .memory.validation import ValidationResult
            vresult = await self.validator.validate_response(
                response.text, context_entries, user_input
            )
            if trace:
                trace.record("validation", "validation_result", {
                    "passed": vresult.passed,
                    "spec_compliant": vresult.spec_compliant,
                    "judgment_score": round(vresult.judgment_score, 3),
                    "issues": vresult.issues,
                })
            if not vresult.passed and self.config.mnemosyne.validation.retry_on_failure:
                messages.append(Message(role="user", content=f"[Validation failed: {'; '.join(vresult.issues)}. Please reconsider.]"))
                response = await self.router.route(user_input, messages, self.tool_registry.get_schemas())

        # 7. Store assistant response and record output trace
        if trace:
            trace.record("output", "response_generated", {
                "length": len(response.text) if response.text else 0,
                "model": response.model,
                "tool_calls_made": loop_count,
            })
        if response.text:
            resp_embedding = self.embeddings.encode_one(response.text)
            await self.store.add_entry(
                content=response.text, role="assistant",
                importance=self._estimate_importance(response.text),
                embedding=resp_embedding,
                token_count=self.embeddings.estimate_tokens(response.text),
                session_id=self.session_id,
            )

        # 8. Update conversation history
        self.messages.append(Message(role="user", content=user_input))
        self.messages.append(Message(role="assistant", content=response.text))

        # Safety: check output
        if self.safety and response.text:
            out_check = await self.safety.check_output(response.text)
            if out_check.sanitized_content:
                response_text = out_check.sanitized_content
            else:
                response_text = response.text
        else:
            response_text = response.text

        # 9. Post-response hooks

        # Identity: learn about the user from this turn
        if self.identity and response.text:
            await self.identity.learn_about_user(user_input, response.text)

        # Phase 2: Feedback calibration
        if self.feedback and self._last_context_entry_ids:
            await self.feedback.calibrate(user_input, self._last_context_entry_ids)
            # Also update identity with sentiment
            sentiment = self.feedback.detect_sentiment(user_input)
            if sentiment and self.identity:
                await self.identity.record_feedback(sentiment)

        # Phase 2: Memory extraction
        if self.extractor and response.text:
            await self.extractor.extract_from_turn(
                user_input, response.text, self._turn_count,
            )

        # Phase 2: Reflection
        if self.reflector:
            reflection = await self.reflector.maybe_reflect(self.messages)
            if reflection and self.identity:
                await self.identity.update_self_from_reflection(reflection)

        # Skill auto-learning
        if self.skill_learner and response.text:
            self.skill_learner.record_interaction(user_input, response.text)

        # Knowledge graph extraction
        if self.knowledge_graph:
            await self.knowledge_graph.extract_and_store(
                f"{user_input} {response.text}", self._turn_count
            )
            await self._obsidian_export_if_enabled("knowledge_graph")

        # Goal detection and progress tracking
        if self.goals:
            await self.goals.detect_goals(user_input)
            await self.goals.detect_progress(user_input)
            await self._obsidian_export_if_enabled("goals")

        # Correction learning
        if self.corrections and response.text:
            correction = self.corrections.detect_correction(user_input, response.text)
            if correction:
                # Previous response was wrong, user is correcting
                prev_response = self.messages[-2].content if len(self.messages) >= 2 else ""
                await self.corrections.store_correction(prev_response[:200], correction, user_input)

        # Auto-tagging
        if self.tagger:
            # Tag the most recent entries
            recent = await self.store.get_recent_entries(limit=2)
            for entry in recent:
                await self.tagger.tag_entry(entry.id, entry.content)

        # Phase 1: Recency decay (periodic)
        mn = self.config.mnemosyne
        if mn.recency_decay.enabled and self._turn_count % mn.recency_decay.decay_interval_turns == 0:
            await self.store.apply_recency_decay(mn.recency_decay.lambda_)

        # Phase 4: Forgetting curves (periodic)
        if self.forgetting and self._turn_count % mn.forgetting.apply_interval_turns == 0:
            await self.forgetting.apply_forgetting()

        # 10. Run consolidation
        await self.consolidator.maybe_consolidate()

        # 11. Commit the decision trace (immutable)
        if trace:
            await trace.commit()

        return response.text

    async def process_stream(self, user_input: str) -> AsyncIterator[str]:
        """Process with streaming output. Yields tokens as they arrive."""
        self._turn_count += 1
        trace = self.tracer.begin_turn(self._turn_count) if self.tracer else None

        if trace:
            trace.start_phase()
            trace.record("input", "user_message", {
                "length": len(user_input), "turn": self._turn_count, "mode": "streaming",
            })

        # Safety: check input
        if self.safety:
            self.safety.reset_turn_counter()
            safety_check = await self.safety.check_input(user_input)
            if safety_check.blocked:
                yield f"[Safety] Input blocked: {'; '.join(safety_check.issues)}"
                return
            if safety_check.issues:
                yield f"[Safety warning: {'; '.join(safety_check.issues)}]\n"
            if safety_check.sanitized_content:
                user_input = safety_check.sanitized_content

        # Steps 1-4 same as process()
        query_embedding = self.embeddings.encode_one(user_input)
        if self.predictor:
            self.predictor.update(query_embedding)
            query_embedding = self.predictor.predict_query_embedding(query_embedding)

        weight_overrides = None
        if self.task_classifier:
            task_type = self.task_classifier.classify(user_input, self.messages)
            weight_overrides = self.task_classifier.get_memory_filter(task_type)

        if trace:
            trace.start_phase()
        context_entries = await self.sdi.select_context(
            user_input, query_embedding, self.config.sdi.context_budget_tokens,
            weight_overrides=weight_overrides,
        )
        context_prompt = self.sdi.build_context_prompt(context_entries)
        self._last_context_entry_ids = [e.id for e in context_entries if e.id > 0]
        if trace:
            trace.record("context_selection", "sdi_scores", {
                "entries_selected": len(context_entries),
                "total_tokens": sum(e.token_count for e in context_entries),
            })

        token_count = self.embeddings.estimate_tokens(user_input)
        await self.store.add_entry(
            content=user_input, role="user",
            importance=self._estimate_importance(user_input),
            embedding=self.embeddings.encode_one(user_input),
            token_count=token_count, session_id=self.session_id,
        )

        system_content = SYSTEM_PROMPT
        if self.identity:
            identity_ctx = self.identity.build_identity_context()
            if identity_ctx:
                system_content += f"\n\n{identity_ctx}"
        if self._session_context:
            system_content += f"\n\n{self._session_context}"
        if context_prompt:
            system_content += f"\n\n{context_prompt}"

        messages = [Message(role="system", content=system_content)]
        messages.extend(self.messages[-20:])
        messages.append(Message(role="user", content=user_input))

        # 5. Stream response
        if trace:
            trace.start_phase()
        accumulated = ""
        async for chunk in self.router.route_stream(
            user_input, messages, self.tool_registry.get_schemas()
        ):
            accumulated += chunk
            yield chunk
        if trace:
            trace.record("routing", "stream_complete", {
                "response_length": len(accumulated),
                "model": "streaming",
            })

        # 7-10. Post-stream: store, learn, consolidate
        if accumulated:
            resp_embedding = self.embeddings.encode_one(accumulated)
            await self.store.add_entry(
                content=accumulated, role="assistant",
                importance=self._estimate_importance(accumulated),
                embedding=resp_embedding,
                token_count=self.embeddings.estimate_tokens(accumulated),
                session_id=self.session_id,
            )

        self.messages.append(Message(role="user", content=user_input))
        self.messages.append(Message(role="assistant", content=accumulated))

        # Post-response hooks (same as process())
        if self.identity and accumulated:
            await self.identity.learn_about_user(user_input, accumulated)
        if self.feedback and self._last_context_entry_ids:
            await self.feedback.calibrate(user_input, self._last_context_entry_ids)
            sentiment = self.feedback.detect_sentiment(user_input)
            if sentiment and self.identity:
                await self.identity.record_feedback(sentiment)
        if self.extractor and accumulated:
            await self.extractor.extract_from_turn(user_input, accumulated, self._turn_count)
        if self.reflector:
            reflection = await self.reflector.maybe_reflect(self.messages)
            if reflection and self.identity:
                await self.identity.update_self_from_reflection(reflection)
        if self.skill_learner and accumulated:
            self.skill_learner.record_interaction(user_input, accumulated)
        if self.knowledge_graph:
            await self.knowledge_graph.extract_and_store(
                f"{user_input} {accumulated}", self._turn_count
            )
            await self._obsidian_export_if_enabled("knowledge_graph")
        if self.goals:
            await self.goals.detect_goals(user_input)
            await self.goals.detect_progress(user_input)
            await self._obsidian_export_if_enabled("goals")
        if self.corrections and accumulated:
            correction = self.corrections.detect_correction(user_input, accumulated)
            if correction:
                prev = self.messages[-2].content if len(self.messages) >= 2 else ""
                await self.corrections.store_correction(prev[:200], correction, user_input)
        if self.tagger:
            recent = await self.store.get_recent_entries(limit=2)
            for entry in recent:
                await self.tagger.tag_entry(entry.id, entry.content)

        mn = self.config.mnemosyne
        if mn.recency_decay.enabled and self._turn_count % mn.recency_decay.decay_interval_turns == 0:
            await self.store.apply_recency_decay(mn.recency_decay.lambda_)
        if self.forgetting and self._turn_count % mn.forgetting.apply_interval_turns == 0:
            await self.forgetting.apply_forgetting()
        await self.consolidator.maybe_consolidate()

        # Commit decision trace
        if trace:
            await trace.commit()

    # --- Utility Methods ---

    def _estimate_importance(self, text: str) -> float:
        """Heuristic importance scoring."""
        score = 0.5
        if "?" in text:
            score += 0.2
        action_words = {"create", "fix", "update", "delete", "implement", "build",
                        "change", "add", "remove", "deploy", "configure", "remember"}
        lower = text.lower()
        if any(w in lower for w in action_words):
            score += 0.15
        score += min(0.15, len(text) / 2000)
        words = text.split()
        cap_ratio = sum(1 for w in words if w and w[0].isupper()) / max(len(words), 1)
        score += cap_ratio * 0.1
        return min(1.0, score)

    async def get_memory_stats(self) -> str:
        stats = await self.store.get_stats()
        return str(stats)

    async def get_health_report(self) -> str:
        report = await self.quality.get_report()
        report += f"\n\n  Router: local success rate {self.router.local_success_rate:.0%}"
        report += f"\n  Compression: {self.compressor.compression_ratio:.1f}x ratio"
        report += f"\n  Turns this session: {self._turn_count}"
        if self.predictor:
            momentum = self.predictor.compute_momentum()
            report += f"\n  Predictive momentum: {'active' if momentum is not None else 'warming up'}"
        return report

    async def get_context_visualization(self, query: str = "") -> str:
        """Show what SDI selected and why (Phase 2)."""
        if not self._last_sdi_scores:
            return "No context selected yet. Send a message first."
        lines = ["SDI Context Selection:"]
        lines.append(f"{'ID':>6} {'Tier':>4} {'Score':>6} {'Imp':>5} {'Rec':>5} {'Uniq':>5} {'Rel':>5} Content")
        lines.append("-" * 80)
        for sdi in self._last_sdi_scores[:15]:
            e = sdi.entry
            c = sdi.components
            content = (e.content[:40] + "...") if len(e.content) > 40 else e.content
            lines.append(
                f"{e.id:>6} {e.tier:>4} {sdi.score:>6.3f} "
                f"{c['importance']:>5.2f} {c['recency']:>5.2f} "
                f"{c['uniqueness']:>5.2f} {c['relevance']:>5.2f} "
                f"{content}"
            )
        return "\n".join(lines)

    async def shutdown(self):
        """Clean shutdown — stop scheduler, generate summary, end session, close DB."""
        # Stop background tasks
        if hasattr(self, 'scheduler') and self.scheduler:
            await self.scheduler.stop()

        # Stop Obsidian watcher
        if self._obsidian_watcher:
            await self._obsidian_watcher.stop()

        # Update user profiles
        if hasattr(self, 'user_manager') and self.user_manager:
            for ctx in self.user_manager._cache.values():
                await self.user_manager.update(ctx)

        # Generate session summary for future wake-ups
        if self.config.mnemosyne.session_continuity.enabled:
            summary = await self._generate_session_summary()
        else:
            summary = None

        # Export session to Obsidian before closing
        if summary:
            await self._obsidian_post_session(summary)

        await self.store.end_session(self.session_id, summary=summary)
        await self.store.close()
        logger.info("Mnemosyne shut down.")


# Backward compatibility
EternalContextAgent = MnemosyneAgent
