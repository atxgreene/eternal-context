"""Telegram channel adapter using python-telegram-bot."""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseChannelAdapter, ChannelMessage, ChannelResponse, ChannelType

logger = logging.getLogger("mnemosyne.telegram")


class TelegramAdapter(BaseChannelAdapter):
    """Telegram bot adapter using python-telegram-bot (polling mode)."""

    channel_type = ChannelType.TELEGRAM

    def __init__(self, token: str, gateway=None, allowed_users: Optional[list[str]] = None):
        self.token = token
        self.gateway = gateway  # Set by gateway after registration
        self.allowed_users = allowed_users  # None = allow all
        self._app = None

    async def start(self):
        """Start the Telegram bot with polling."""
        try:
            from telegram import Update
            from telegram.ext import (
                Application, CommandHandler, MessageHandler, filters, ContextTypes,
            )
        except ImportError:
            logger.error("python-telegram-bot not installed. Run: pip install python-telegram-bot")
            return

        self._app = Application.builder().token(self.token).build()

        # Command handlers
        self._app.add_handler(CommandHandler("start", self._cmd_start))
        self._app.add_handler(CommandHandler("help", self._cmd_help))
        self._app.add_handler(CommandHandler("status", self._cmd_status))
        self._app.add_handler(CommandHandler("memory", self._cmd_memory))
        self._app.add_handler(CommandHandler("identity", self._cmd_identity))
        self._app.add_handler(CommandHandler("safety", self._cmd_safety))

        # Message handler
        self._app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self._on_message)
        )

        logger.info("Telegram bot starting (polling)...")
        await self._app.initialize()
        await self._app.start()
        await self._app.updater.start_polling()

        # Keep running
        import asyncio
        while True:
            await asyncio.sleep(1)

    async def stop(self):
        if self._app:
            await self._app.updater.stop()
            await self._app.stop()
            await self._app.shutdown()

    async def send(self, response: ChannelResponse):
        """Send a message to a Telegram chat."""
        if self._app and response.chat_id:
            await self._app.bot.send_message(
                chat_id=response.chat_id,
                text=response.text[:4096],  # Telegram message limit
            )

    def normalize(self, update) -> ChannelMessage:
        """Convert Telegram Update to ChannelMessage."""
        user = update.effective_user
        return ChannelMessage(
            channel=ChannelType.TELEGRAM,
            user_id=str(user.id),
            text=update.message.text or "",
            message_id=str(update.message.message_id),
            username=user.username,
            display_name=user.first_name or user.username or str(user.id),
            chat_id=str(update.effective_chat.id),
            is_group=update.effective_chat.type != "private",
        )

    def _check_allowed(self, user_id: str) -> bool:
        if self.allowed_users is None:
            return True
        return user_id in self.allowed_users

    # --- Command Handlers ---

    async def _cmd_start(self, update, context):
        from .. import theme
        await update.message.reply_text(
            "(o.o) Mnemosyne -- The Owl of Memory\n\n"
            "I remember everything across conversations.\n"
            "Just chat naturally. I learn from every interaction.\n\n"
            "Commands: /help /status /memory /identity /safety"
        )

    async def _cmd_help(self, update, context):
        await update.message.reply_text(
            "Commands:\n"
            "/start - Introduction\n"
            "/status - Agent status\n"
            "/memory - Memory statistics\n"
            "/identity - Who I know you as\n"
            "/safety - Safety report\n\n"
            "Just send any message to chat!"
        )

    async def _cmd_status(self, update, context):
        if self.gateway:
            report = await self.gateway.agent.get_health_report()
            await update.message.reply_text(f"(o.o) Status\n{report}")

    async def _cmd_memory(self, update, context):
        if self.gateway:
            stats = await self.gateway.agent.get_memory_stats()
            await update.message.reply_text(f"(o.o) Memory\n{stats}")

    async def _cmd_identity(self, update, context):
        if self.gateway and self.gateway.agent.identity:
            summary = self.gateway.agent.identity.get_identity_summary()
            await update.message.reply_text(f"(o.o) Identity\n{summary}")

    async def _cmd_safety(self, update, context):
        if self.gateway and self.gateway.agent.safety:
            report = await self.gateway.agent.safety.get_safety_report()
            await update.message.reply_text(f"(o.o) Safety\n{report}")

    # --- Message Handler ---

    async def _on_message(self, update, context):
        user_id = str(update.effective_user.id)

        if not self._check_allowed(user_id):
            await update.message.reply_text("Access denied.")
            return

        if not self.gateway:
            await update.message.reply_text("Agent not connected.")
            return

        message = self.normalize(update)
        response = await self.gateway.process_message(message)

        # Send response (split if too long for Telegram)
        text = response.text
        while text:
            chunk = text[:4096]
            await update.message.reply_text(chunk)
            text = text[4096:]
