"""Slack channel adapter using slack-bolt (socket mode)."""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseChannelAdapter, ChannelMessage, ChannelResponse, ChannelType

logger = logging.getLogger("mnemosyne.slack")


class SlackAdapter(BaseChannelAdapter):
    """Slack bot adapter using slack-bolt in socket mode (no public URL needed)."""

    channel_type = ChannelType.SLACK

    def __init__(
        self,
        bot_token: str,
        app_token: str,
        gateway=None,
        allowed_channels: Optional[list[str]] = None,
    ):
        self.bot_token = bot_token
        self.app_token = app_token
        self.gateway = gateway
        self.allowed_channels = allowed_channels
        self._app = None
        self._handler = None

    async def start(self):
        """Start the Slack bot in socket mode."""
        try:
            from slack_bolt.async_app import AsyncApp
            from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
        except ImportError:
            logger.error(
                "slack-bolt not installed. Run: pip install slack-bolt aiohttp"
            )
            return

        self._app = AsyncApp(token=self.bot_token)

        # Register event handlers
        @self._app.event("message")
        async def handle_message(event, say):
            # Skip bot messages
            if event.get("bot_id") or event.get("subtype"):
                return

            channel_id = event.get("channel", "")
            if self.allowed_channels and channel_id not in self.allowed_channels:
                return

            user_id = event.get("user", "unknown")
            text = event.get("text", "")
            if not text:
                return

            message = ChannelMessage(
                channel=ChannelType.SLACK,
                user_id=user_id,
                text=text,
                message_id=event.get("ts", ""),
                chat_id=channel_id,
                is_group=event.get("channel_type") != "im",
                raw=event,
            )

            if self.gateway:
                response = await self.gateway.process_message(message)
                await say(text=response.text, thread_ts=event.get("thread_ts") or event.get("ts"))

        @self._app.event("app_mention")
        async def handle_mention(event, say):
            user_id = event.get("user", "unknown")
            text = event.get("text", "").strip()
            # Remove the @mention from the text
            import re
            text = re.sub(r"<@[A-Z0-9]+>", "", text).strip()
            if not text:
                await say("(o.o) How can I help?", thread_ts=event.get("ts"))
                return

            message = ChannelMessage(
                channel=ChannelType.SLACK,
                user_id=user_id,
                text=text,
                message_id=event.get("ts", ""),
                chat_id=event.get("channel", ""),
                is_group=True,
                raw=event,
            )

            if self.gateway:
                response = await self.gateway.process_message(message)
                await say(text=response.text, thread_ts=event.get("ts"))

        # Slash commands
        @self._app.command("/mnem")
        async def handle_slash(ack, command, say):
            await ack()
            text = command.get("text", "").strip()
            user_id = command.get("user_id", "unknown")

            if text == "status" and self.gateway:
                report = await self.gateway.agent.get_health_report()
                await say(f"```\n(o.o) Status\n{report}\n```")
                return

            if text == "memory" and self.gateway:
                stats = await self.gateway.agent.get_memory_stats()
                await say(f"```\n(o.o) Memory\n{stats}\n```")
                return

            if text == "identity" and self.gateway and self.gateway.agent.identity:
                summary = self.gateway.agent.identity.get_identity_summary()
                await say(f"```\n(o.o) Identity\n{summary}\n```")
                return

            if not text:
                await say(
                    "(o.o) Mnemosyne -- The Owl of Memory\n"
                    "Usage: `/mnem <your message>` or `/mnem status|memory|identity`"
                )
                return

            message = ChannelMessage(
                channel=ChannelType.SLACK,
                user_id=user_id,
                text=text,
                chat_id=command.get("channel_id", ""),
            )
            if self.gateway:
                response = await self.gateway.process_message(message)
                await say(response.text)

        logger.info("Slack bot starting (socket mode)...")
        self._handler = AsyncSocketModeHandler(self._app, self.app_token)
        await self._handler.start_async()

    async def stop(self):
        if self._handler:
            await self._handler.close_async()

    async def send(self, response: ChannelResponse):
        if self._app and response.chat_id:
            from slack_bolt.async_app import AsyncApp
            await self._app.client.chat_postMessage(
                channel=response.chat_id,
                text=response.text,
                thread_ts=response.reply_to,
            )
