"""Discord channel adapter using discord.py."""

from __future__ import annotations

import logging
from typing import Optional

from .base import BaseChannelAdapter, ChannelMessage, ChannelResponse, ChannelType

logger = logging.getLogger("mnemosyne.discord")


class DiscordAdapter(BaseChannelAdapter):
    """Discord bot adapter using discord.py."""

    channel_type = ChannelType.DISCORD

    def __init__(self, token: str, gateway=None, allowed_guilds: Optional[list[str]] = None):
        self.token = token
        self.gateway = gateway
        self.allowed_guilds = allowed_guilds
        self._bot = None

    async def start(self):
        """Start the Discord bot."""
        try:
            import discord
            from discord.ext import commands
        except ImportError:
            logger.error("discord.py not installed. Run: pip install discord.py")
            return

        intents = discord.Intents.default()
        intents.message_content = True
        self._bot = commands.Bot(command_prefix="!", intents=intents)

        @self._bot.event
        async def on_ready():
            logger.info(f"Discord bot connected as {self._bot.user}")

        @self._bot.command(name="status")
        async def status(ctx):
            if self.gateway:
                report = await self.gateway.agent.get_health_report()
                await ctx.send(f"```\n(o.o) Status\n{report}\n```")

        @self._bot.command(name="memory")
        async def memory(ctx):
            if self.gateway:
                stats = await self.gateway.agent.get_memory_stats()
                await ctx.send(f"```\n(o.o) Memory\n{stats}\n```")

        @self._bot.command(name="identity")
        async def identity(ctx):
            if self.gateway and self.gateway.agent.identity:
                summary = self.gateway.agent.identity.get_identity_summary()
                await ctx.send(f"```\n(o.o) Identity\n{summary}\n```")

        @self._bot.command(name="mnem")
        async def mnem_cmd(ctx, *, query: str = ""):
            if not query:
                await ctx.send("Usage: !mnem <your message>")
                return
            if self.gateway:
                message = self._normalize_ctx(ctx, query)
                response = await self.gateway.process_message(message)
                # Discord has a 2000 char limit
                text = response.text
                while text:
                    await ctx.send(text[:2000])
                    text = text[2000:]

        @self._bot.event
        async def on_message(message):
            if message.author == self._bot.user:
                return
            # Process commands first
            await self._bot.process_commands(message)
            # Only process DMs as regular messages (not guild messages without prefix)
            if message.guild is None and not message.content.startswith("!"):
                msg = ChannelMessage(
                    channel=ChannelType.DISCORD,
                    user_id=str(message.author.id),
                    text=message.content,
                    message_id=str(message.id),
                    username=str(message.author),
                    display_name=message.author.display_name,
                    chat_id=str(message.channel.id),
                    is_group=False,
                )
                if self.gateway:
                    response = await self.gateway.process_message(msg)
                    await message.channel.send(response.text[:2000])

        logger.info("Discord bot starting...")
        await self._bot.start(self.token)

    async def stop(self):
        if self._bot:
            await self._bot.close()

    async def send(self, response: ChannelResponse):
        if self._bot and response.chat_id:
            channel = self._bot.get_channel(int(response.chat_id))
            if channel:
                await channel.send(response.text[:2000])

    def _normalize_ctx(self, ctx, text: str) -> ChannelMessage:
        return ChannelMessage(
            channel=ChannelType.DISCORD,
            user_id=str(ctx.author.id),
            text=text,
            message_id=str(ctx.message.id),
            username=str(ctx.author),
            display_name=ctx.author.display_name,
            chat_id=str(ctx.channel.id),
            is_group=ctx.guild is not None,
        )
