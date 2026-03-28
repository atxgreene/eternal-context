"""Channel Gateway -- routes messages from any channel through the agent."""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from ..agent import MnemosyneAgent
from .base import BaseChannelAdapter, ChannelMessage, ChannelResponse, ChannelType

logger = logging.getLogger("mnemosyne.gateway")


class ChannelGateway:
    """Central gateway that connects all channel adapters to the agent.

    Messages from any channel flow through:
      Channel Adapter -> normalize -> Gateway -> Agent.process -> Gateway -> Channel Adapter.send
    """

    def __init__(self, agent: MnemosyneAgent):
        self.agent = agent
        self.adapters: dict[ChannelType, BaseChannelAdapter] = {}
        self._running = False

    def register(self, adapter: BaseChannelAdapter):
        """Register a channel adapter."""
        self.adapters[adapter.channel_type] = adapter
        logger.info(f"Registered channel: {adapter.channel_type.value}")

    async def process_message(self, message: ChannelMessage) -> ChannelResponse:
        """Process a message from any channel through the agent."""
        logger.debug(
            f"[{message.channel.value}] {message.user_id}: {message.text[:50]}"
        )

        # Process through the agent
        try:
            response_text = await self.agent.process(message.text)
        except Exception as e:
            logger.error(f"Agent error: {e}")
            response_text = f"[Error processing message: {e}]"

        return ChannelResponse(
            text=response_text,
            channel=message.channel,
            user_id=message.user_id,
            chat_id=message.chat_id,
            reply_to=message.message_id,
        )

    async def start_all(self):
        """Start all registered channel adapters."""
        self._running = True
        tasks = []
        for channel_type, adapter in self.adapters.items():
            logger.info(f"Starting {channel_type.value} adapter...")
            tasks.append(asyncio.create_task(adapter.start()))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def stop_all(self):
        """Stop all channel adapters."""
        self._running = False
        for channel_type, adapter in self.adapters.items():
            try:
                await adapter.stop()
                logger.info(f"Stopped {channel_type.value} adapter")
            except Exception as e:
                logger.error(f"Error stopping {channel_type.value}: {e}")

    @property
    def active_channels(self) -> list[str]:
        return [ct.value for ct in self.adapters.keys()]
