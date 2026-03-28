"""Mnemosyne Server -- multi-channel runner for Telegram, Discord, REST API."""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from .agent import MnemosyneAgent
from .channels.gateway import ChannelGateway
from .config import load_config


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def run_server(config_path: str | None = None):
    """Start Mnemosyne with all configured channels."""
    setup_logging()
    logger = logging.getLogger("mnemosyne.server")

    config = load_config(config_path)
    agent = MnemosyneAgent(config)
    await agent.initialize()

    gateway = ChannelGateway(agent)

    # --- Register enabled channels ---

    # Telegram
    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if tg_token:
        from .channels.telegram import TelegramAdapter
        allowed = os.environ.get("TELEGRAM_ALLOWED_USERS", "").split(",")
        allowed = [u.strip() for u in allowed if u.strip()] or None
        tg = TelegramAdapter(token=tg_token, gateway=gateway, allowed_users=allowed)
        tg.gateway = gateway
        gateway.register(tg)
        logger.info("Telegram channel configured")

    # Discord
    dc_token = os.environ.get("DISCORD_BOT_TOKEN", "")
    if dc_token:
        from .channels.discord_bot import DiscordAdapter
        dc = DiscordAdapter(token=dc_token, gateway=gateway)
        dc.gateway = gateway
        gateway.register(dc)
        logger.info("Discord channel configured")

    # Slack
    slack_bot_token = os.environ.get("SLACK_BOT_TOKEN", "")
    slack_app_token = os.environ.get("SLACK_APP_TOKEN", "")
    if slack_bot_token and slack_app_token:
        from .channels.slack_bot import SlackAdapter
        slack_channels = os.environ.get("SLACK_ALLOWED_CHANNELS", "").split(",")
        slack_channels = [c.strip() for c in slack_channels if c.strip()] or None
        sl = SlackAdapter(
            bot_token=slack_bot_token, app_token=slack_app_token,
            gateway=gateway, allowed_channels=slack_channels,
        )
        sl.gateway = gateway
        gateway.register(sl)
        logger.info("Slack channel configured (socket mode)")

    # REST API (always enabled)
    from .channels.rest_api import RESTAPIAdapter
    api_port = int(os.environ.get("API_PORT", "8000"))
    api_auth = os.environ.get("API_REQUIRE_AUTH", "true").lower() == "true"
    api = RESTAPIAdapter(
        gateway=gateway, host="0.0.0.0", port=api_port, require_auth=api_auth,
    )
    api.gateway = gateway
    gateway.register(api)
    logger.info(f"REST API configured on port {api_port}")

    # Start
    channels = gateway.active_channels
    logger.info(f"Starting Mnemosyne server with channels: {', '.join(channels)}")

    try:
        await gateway.start_all()
    except KeyboardInterrupt:
        pass
    finally:
        await gateway.stop_all()
        await agent.shutdown()


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(run_server(config_path))


if __name__ == "__main__":
    main()
