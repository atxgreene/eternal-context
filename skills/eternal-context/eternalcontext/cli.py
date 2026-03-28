"""Async REPL interface for the Mnemosyne agent."""

from __future__ import annotations

import asyncio
import logging
import sys

from .agent import MnemosyneAgent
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
    logger = logging.getLogger("mnemosyne")

    config = load_config(config_path)
    agent = MnemosyneAgent(config)

    try:
        await agent.initialize()
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        sys.exit(1)

    prompt = config.cli.prompt
    streaming = config.mnemosyne.streaming.enabled
    print(f"\nMnemosyne Agent v0.2.0")
    print(f"Session: {agent.session_id[:8]}")
    print(f"Model: {agent.router.local_model.name() if agent.router else 'none'}")
    print(f"Streaming: {'on' if streaming else 'off'}")
    print(f"Type 'exit' to quit. Commands: memory, health, context, tasks, audit\n")

    try:
        while True:
            try:
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: input(prompt)
                )
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # --- REPL Commands ---
            cmd = user_input.lower()

            if cmd in ("exit", "quit", "q"):
                print("Goodbye.")
                break

            if cmd == "memory":
                print(await agent.get_memory_stats())
                continue

            if cmd == "health":
                print(await agent.get_health_report())
                continue

            if cmd == "session":
                print(f"Session ID: {agent.session_id}")
                print(f"Conversation turns: {agent._turn_count}")
                continue

            if cmd == "context":
                print(await agent.get_context_visualization())
                continue

            if cmd == "tasks":
                if agent.heartbeat:
                    tasks = await agent.heartbeat.get_pending_tasks()
                    if tasks:
                        for t in tasks:
                            print(f"  [{t.status}] {t.task_id}: {t.description} ({t.progress:.0%})")
                    else:
                        print("  No pending tasks.")
                else:
                    print("  Heartbeat not enabled.")
                continue

            if cmd.startswith("resume "):
                task_id = cmd.split(" ", 1)[1].strip()
                if agent.heartbeat:
                    state = await agent.heartbeat.resume(task_id)
                    if state:
                        print(f"Resumed task {task_id}: {state.description}")
                    else:
                        print(f"Task {task_id} not found.")
                else:
                    print("Heartbeat not enabled.")
                continue

            if cmd == "audit":
                if agent.config.mnemosyne.adversarial.enabled:
                    from .testing.adversarial import AdversarialTester
                    tester = AdversarialTester(agent.store, agent.embeddings)
                    print("Running memory audit...")
                    results = await tester.run_full_audit()
                    for k, v in results.items():
                        print(f"  {k}: {v}")
                else:
                    print("Adversarial testing not enabled.")
                continue

            if cmd == "predict":
                if agent.predictor:
                    momentum = agent.predictor.compute_momentum()
                    if momentum is not None:
                        import numpy as np
                        print(f"  Momentum magnitude: {np.linalg.norm(momentum):.4f}")
                        print(f"  Window: {len(agent.predictor._recent_embeddings)} embeddings")
                    else:
                        print("  Momentum not yet computed (need 2+ turns).")
                else:
                    print("  Predictive retrieval not enabled.")
                continue

            # --- Process user input ---
            try:
                if streaming:
                    sys.stdout.write("\n")
                    async for chunk in agent.process_stream(user_input):
                        try:
                            sys.stdout.write(chunk)
                        except UnicodeEncodeError:
                            # Windows cp1252 can't handle some Unicode — strip problematic chars
                            sys.stdout.write(chunk.encode("ascii", errors="replace").decode("ascii"))
                        sys.stdout.flush()
                    sys.stdout.write("\n\n")
                    sys.stdout.flush()
                else:
                    response = await agent.process(user_input)
                    print(f"\n{response}\n")
            except Exception as e:
                logger.error(f"Error: {e}", exc_info=True)
                print(f"[Error: {e}]")

    finally:
        await agent.shutdown()


def main():
    """Synchronous entry point."""
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(async_main(config_path))
