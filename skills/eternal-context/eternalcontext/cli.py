"""Async REPL interface for the EternalContext agent."""

from __future__ import annotations

import asyncio
import logging
import sys

from .agent import EternalContextAgent
from .config import load_config


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def async_main(config_path: str | None = None):
    """Main async entry point."""
    setup_logging()
    logger = logging.getLogger("eternalcontext")

    config = load_config(config_path)
    agent = EternalContextAgent(config)

    try:
        await agent.initialize()
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        sys.exit(1)

    prompt = config.cli.prompt
    print(f"\nEternalContext Agent v0.1.0")
    print(f"Session: {agent.session_id[:8]}")
    print(f"Model: {agent.model.name() if agent.model else 'none'}")
    print(f"Type 'exit' to quit, 'memory' for stats, 'health' for quality report.\n")

    try:
        while True:
            try:
                # Use asyncio-compatible input
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: input(prompt)
                )
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "q"):
                print("Goodbye.")
                break

            if user_input.lower() == "memory":
                stats = await agent.get_memory_stats()
                print(stats)
                continue

            if user_input.lower() == "health":
                report = await agent.get_health_report()
                print(report)
                continue

            if user_input.lower() == "session":
                print(f"Session ID: {agent.session_id}")
                print(f"Conversation turns: {len(agent.messages) // 2}")
                continue

            try:
                response = await agent.process(user_input)
                print(f"\n{response}\n")
            except Exception as e:
                logger.error(f"Error processing input: {e}", exc_info=True)
                print(f"[Error: {e}]")

    finally:
        await agent.shutdown()


def main():
    """Synchronous entry point."""
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(async_main(config_path))
