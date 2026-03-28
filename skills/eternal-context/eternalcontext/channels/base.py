"""Unified message schema and base channel adapter."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ChannelType(Enum):
    CLI = "cli"
    TELEGRAM = "telegram"
    DISCORD = "discord"
    SLACK = "slack"
    REST_API = "rest_api"
    WEBHOOK = "webhook"


@dataclass
class ChannelMessage:
    """Unified message format across all channels.

    Every platform-specific message gets normalized to this before processing.
    """
    channel: ChannelType
    user_id: str
    text: str
    timestamp: float = field(default_factory=time.time)
    # Optional platform metadata
    message_id: Optional[str] = None
    reply_to: Optional[str] = None
    username: Optional[str] = None
    display_name: Optional[str] = None
    chat_id: Optional[str] = None  # Group/channel ID
    is_group: bool = False
    attachments: list[dict] = field(default_factory=list)
    raw: Optional[dict] = None  # Original platform payload


@dataclass
class ChannelResponse:
    """Response to send back through a channel."""
    text: str
    channel: ChannelType
    user_id: str
    chat_id: Optional[str] = None
    reply_to: Optional[str] = None
    # Rich content
    images: list[str] = field(default_factory=list)
    buttons: list[dict] = field(default_factory=list)


class BaseChannelAdapter(ABC):
    """Abstract base for all channel adapters."""

    channel_type: ChannelType

    @abstractmethod
    async def start(self):
        """Start listening for messages."""
        ...

    @abstractmethod
    async def stop(self):
        """Stop the channel adapter."""
        ...

    @abstractmethod
    async def send(self, response: ChannelResponse):
        """Send a response through this channel."""
        ...

    def normalize(self, raw_message: dict) -> ChannelMessage:
        """Convert platform-specific message to unified format. Override per channel."""
        return ChannelMessage(
            channel=self.channel_type,
            user_id=raw_message.get("user_id", "unknown"),
            text=raw_message.get("text", ""),
            raw=raw_message,
        )
