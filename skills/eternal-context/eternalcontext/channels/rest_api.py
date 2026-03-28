"""REST API channel -- aiohttp server with JWT auth, rate limiting, health checks."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from .base import BaseChannelAdapter, ChannelMessage, ChannelResponse, ChannelType

logger = logging.getLogger("mnemosyne.api")


@dataclass
class APIUser:
    id: str
    username: str
    password_hash: str
    role: str = "user"
    api_key: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class RESTAPIAdapter(BaseChannelAdapter):
    """REST API server with auth, rate limiting, and Prometheus metrics."""

    channel_type = ChannelType.REST_API

    def __init__(
        self,
        gateway=None,
        host: str = "0.0.0.0",
        port: int = 8000,
        require_auth: bool = True,
    ):
        self.gateway = gateway
        self.host = host
        self.port = port
        self.require_auth = require_auth
        self._app = None
        self._runner = None

        # Auth state
        self.users: dict[str, APIUser] = {}
        self.sessions: dict[str, dict] = {}  # session_id -> {user_id, created_at}
        self.api_keys: dict[str, str] = {}   # api_key -> user_id

        # Rate limiting (in-memory, no Redis dependency)
        self._rate_counts: dict[str, list[float]] = {}
        self.rate_limit = 60  # requests per minute
        self.rate_window = 60  # seconds

        # Metrics
        self.metrics = {
            "requests_total": 0,
            "messages_processed": 0,
            "errors_total": 0,
            "active_sessions": 0,
        }

    async def start(self):
        """Start the REST API server."""
        try:
            from aiohttp import web
        except ImportError:
            logger.error("aiohttp not installed. Run: pip install aiohttp")
            return

        self._app = web.Application(middlewares=[self._auth_middleware])
        self._setup_routes()

        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        logger.info(f"REST API listening on {self.host}:{self.port}")

        # Keep running
        import asyncio
        while True:
            await asyncio.sleep(1)

    async def stop(self):
        if self._runner:
            await self._runner.cleanup()

    async def send(self, response: ChannelResponse):
        pass  # REST is request/response, no push

    def _setup_routes(self):
        from aiohttp import web
        r = self._app.router
        r.add_get("/", self._handle_index)
        r.add_get("/health", self._handle_health)
        r.add_get("/metrics", self._handle_metrics)
        r.add_post("/api/auth/register", self._handle_register)
        r.add_post("/api/auth/login", self._handle_login)
        r.add_post("/api/chat", self._handle_chat)
        r.add_get("/api/memory", self._handle_memory)
        r.add_get("/api/identity", self._handle_identity)
        r.add_get("/api/safety", self._handle_safety)
        r.add_get("/api/health-report", self._handle_health_report)

    # --- Middleware ---

    @staticmethod
    def _auth_middleware_factory(adapter):
        from aiohttp import web

        @web.middleware
        async def middleware(request, handler):
            public = {"/", "/health", "/metrics", "/api/auth/login", "/api/auth/register"}
            if request.path in public:
                return await handler(request)

            if not adapter.require_auth:
                request["user_id"] = "anonymous"
                return await handler(request)

            # Check API key
            api_key = request.headers.get("X-API-Key", "")
            if api_key and api_key in adapter.api_keys:
                request["user_id"] = adapter.api_keys[api_key]
                return await handler(request)

            # Check Bearer token
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                session_id = auth[7:]
                if session_id in adapter.sessions:
                    request["user_id"] = adapter.sessions[session_id]["user_id"]
                    return await handler(request)

            return web.json_response({"error": "Unauthorized"}, status=401)

        return middleware

    @property
    def _auth_middleware(self):
        return self._auth_middleware_factory(self)

    # --- Rate Limiting ---

    def _check_rate_limit(self, key: str) -> bool:
        now = time.time()
        if key not in self._rate_counts:
            self._rate_counts[key] = []
        self._rate_counts[key] = [t for t in self._rate_counts[key] if now - t < self.rate_window]
        if len(self._rate_counts[key]) >= self.rate_limit:
            return False
        self._rate_counts[key].append(now)
        return True

    # --- Auth Helpers ---

    @staticmethod
    def _hash(password: str) -> str:
        return hashlib.sha256(password.encode()).hexdigest()

    # --- Handlers ---

    async def _handle_index(self, request):
        from aiohttp import web
        self.metrics["requests_total"] += 1
        return web.json_response({
            "name": "Mnemosyne API",
            "version": "0.2.0",
            "endpoints": ["/health", "/api/auth/login", "/api/chat", "/api/memory",
                          "/api/identity", "/api/safety", "/api/health-report"],
        })

    async def _handle_health(self, request):
        from aiohttp import web
        return web.json_response({
            "status": "healthy",
            "agent": self.gateway is not None,
            "channels": self.gateway.active_channels if self.gateway else [],
        })

    async def _handle_metrics(self, request):
        from aiohttp import web
        m = dict(self.metrics)
        if self.gateway:
            stats = await self.gateway.agent.store.get_stats()
            m["memory_entries"] = stats.total_entries
            m["memory_anchors"] = stats.tier3_anchors
        return web.json_response(m)

    async def _handle_register(self, request):
        from aiohttp import web
        data = await request.json()
        username = data.get("username", "")
        password = data.get("password", "")
        if not username or not password:
            return web.json_response({"error": "username and password required"}, status=400)
        if any(u.username == username for u in self.users.values()):
            return web.json_response({"error": "username taken"}, status=409)

        user_id = str(uuid.uuid4())[:8]
        api_key = f"mnem_{uuid.uuid4().hex[:24]}"
        self.users[user_id] = APIUser(
            id=user_id, username=username,
            password_hash=self._hash(password), api_key=api_key,
        )
        self.api_keys[api_key] = user_id
        return web.json_response({"user_id": user_id, "api_key": api_key})

    async def _handle_login(self, request):
        from aiohttp import web
        data = await request.json()
        username = data.get("username", "")
        password = data.get("password", "")
        pw_hash = self._hash(password)

        for user in self.users.values():
            if user.username == username and user.password_hash == pw_hash:
                session_id = str(uuid.uuid4())
                self.sessions[session_id] = {"user_id": user.id, "created_at": time.time()}
                self.metrics["active_sessions"] = len(self.sessions)
                return web.json_response({
                    "session_id": session_id,
                    "user_id": user.id,
                    "api_key": user.api_key,
                })

        return web.json_response({"error": "invalid credentials"}, status=401)

    async def _handle_chat(self, request):
        from aiohttp import web
        user_id = request.get("user_id", "anonymous")

        if not self._check_rate_limit(f"chat:{user_id}"):
            return web.json_response({"error": "rate limit exceeded"}, status=429)

        data = await request.json()
        message_text = data.get("message", "")
        if not message_text:
            return web.json_response({"error": "message required"}, status=400)

        if not self.gateway:
            return web.json_response({"error": "agent not connected"}, status=503)

        message = ChannelMessage(
            channel=ChannelType.REST_API,
            user_id=user_id,
            text=message_text,
        )
        response = await self.gateway.process_message(message)
        self.metrics["messages_processed"] += 1

        return web.json_response({
            "response": response.text,
            "user_id": user_id,
        })

    async def _handle_memory(self, request):
        from aiohttp import web
        if self.gateway:
            stats = await self.gateway.agent.get_memory_stats()
            return web.json_response({"memory": stats})
        return web.json_response({"error": "agent not connected"}, status=503)

    async def _handle_identity(self, request):
        from aiohttp import web
        if self.gateway and self.gateway.agent.identity:
            summary = self.gateway.agent.identity.get_identity_summary()
            return web.json_response({"identity": summary})
        return web.json_response({"error": "identity not available"}, status=503)

    async def _handle_safety(self, request):
        from aiohttp import web
        if self.gateway and self.gateway.agent.safety:
            report = await self.gateway.agent.safety.get_safety_report()
            return web.json_response({"safety": report})
        return web.json_response({"error": "safety not available"}, status=503)

    async def _handle_health_report(self, request):
        from aiohttp import web
        if self.gateway:
            report = await self.gateway.agent.get_health_report()
            return web.json_response({"report": report})
        return web.json_response({"error": "agent not connected"}, status=503)
