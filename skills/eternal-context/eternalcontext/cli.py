"""Async REPL interface for the Mnemosyne agent."""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from . import theme
from .agent import MnemosyneAgent
from .config import load_config
from .onboarding import apply_overrides, check_first_run, mark_initialized, run_onboarding


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s {theme.DIM}[%(name)s]{theme.RESET} %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def async_main(config_path: str | None = None):
    """Main async entry point."""
    setup_logging()
    logger = logging.getLogger("mnemosyne")

    config = load_config(config_path)
    data_dir = config.base_dir / config.memory.database_path
    data_dir = Path(data_dir).parent

    # First-run onboarding
    if await check_first_run(data_dir):
        try:
            overrides = await run_onboarding(config.base_dir)
            apply_overrides(config, overrides)
            await mark_initialized(data_dir)
        except Exception as e:
            logger.debug(f"Onboarding skipped: {e}")
            # Non-interactive mode (piped input) — skip wizard
            data_dir.mkdir(parents=True, exist_ok=True)
            await mark_initialized(data_dir)

    agent = MnemosyneAgent(config)

    try:
        await agent.initialize()
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        sys.exit(1)

    # Themed startup
    streaming = config.mnemosyne.streaming.enabled
    has_sessions = bool(agent._session_context)

    if has_sessions:
        print(theme.SESSION_WAKE)
    else:
        print(theme.STARTUP_BANNER)

    # Status line
    model_name = agent.router.local_model.name() if agent.router else "none"
    print(f"  {theme.DIM}Session:{theme.RESET}   {agent.session_id[:8]}")
    print(f"  {theme.DIM}Model:{theme.RESET}     {model_name}")
    print(f"  {theme.DIM}Streaming:{theme.RESET} {'on' if streaming else 'off'}")
    stats = await agent.store.get_stats()
    print(f"  {theme.DIM}Memories:{theme.RESET}  {stats.total_entries} entries, {stats.tier3_anchors} anchors")
    user_name = getattr(config, '_user_name', None)
    if user_name:
        print(f"  {theme.DIM}User:{theme.RESET}      {user_name}")
    print(f"\n  {theme.DIM}Commands: memory, health, identity, safety, context, tools, tasks, audit, predict, users, plugins, scheduler, export, sync, vault, exit{theme.RESET}\n")

    prompt = f"{theme.MAGENTA}mnem>{theme.RESET} "

    try:
        while True:
            try:
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: input(prompt)
                )
            except (EOFError, KeyboardInterrupt):
                print(theme.GOODBYE)
                break

            user_input = user_input.strip()
            if not user_input:
                continue

            # --- REPL Commands ---
            cmd = user_input.lower()

            if cmd in ("exit", "quit", "q"):
                print(theme.GOODBYE)
                break

            if cmd == "memory":
                owl = theme.OWL_SMALL
                s = await agent.store.get_stats()
                print(f"\n  {owl} {theme.CYAN}Memory Stats{theme.RESET}")
                print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                print(f"  Tier 1 (Working):    {theme.WHITE}{s.tier1_entries}{theme.RESET} entries, ~{s.tier1_tokens} tokens")
                print(f"  Tier 2 (Short-term): {theme.WHITE}{s.tier2_entries}{theme.RESET} entries, ~{s.tier2_tokens} tokens")
                print(f"  Tier 3 (Long-term):  {theme.WHITE}{s.tier3_anchors}{theme.RESET} anchors")
                print(f"  Total:               {theme.BOLD}{s.total_entries}{theme.RESET} entries")
                print(f"  Sessions:            {s.sessions}\n")
                continue

            if cmd == "health":
                print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Health Report{theme.RESET}")
                print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                report = await agent.get_health_report()
                print(report + "\n")
                continue

            if cmd == "session":
                print(f"\n  Session: {agent.session_id}")
                print(f"  Turns:   {agent._turn_count}\n")
                continue

            if cmd == "identity" or cmd == "whoami":
                if agent.identity:
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Identity Profile{theme.RESET}")
                    print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                    print(agent.identity.get_identity_summary())
                    print()
                else:
                    print(theme.info("Identity system not initialized.\n"))
                continue

            if cmd == "safety":
                if agent.safety:
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Safety Status{theme.RESET}")
                    print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                    report = await agent.safety.get_safety_report()
                    print(report)
                    print()
                else:
                    print(theme.info("Safety system not initialized.\n"))
                continue

            if cmd == "context":
                viz = await agent.get_context_visualization()
                print(f"\n{viz}\n")
                continue

            if cmd == "tasks":
                if agent.heartbeat:
                    tasks = await agent.heartbeat.get_pending_tasks()
                    if tasks:
                        print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Pending Tasks{theme.RESET}")
                        for t in tasks:
                            status_color = theme.GREEN if t.status == "running" else theme.YELLOW
                            print(f"  {status_color}[{t.status}]{theme.RESET} {t.task_id}: {t.description} ({t.progress:.0%})")
                        print()
                    else:
                        print(theme.info("No pending tasks.\n"))
                else:
                    print(theme.info("Heartbeat not enabled.\n"))
                continue

            if cmd.startswith("resume "):
                task_id = cmd.split(" ", 1)[1].strip()
                if agent.heartbeat:
                    state = await agent.heartbeat.resume(task_id)
                    if state:
                        print(theme.success(f"Resumed task {task_id}: {state.description}\n"))
                    else:
                        print(theme.error(f"Task {task_id} not found.\n"))
                else:
                    print(theme.info("Heartbeat not enabled.\n"))
                continue

            if cmd == "audit":
                if agent.config.mnemosyne.adversarial.enabled:
                    from .testing.adversarial import AdversarialTester
                    tester = AdversarialTester(agent.store, agent.embeddings)
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Memory Audit{theme.RESET}")
                    print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                    results = await tester.run_full_audit()
                    for k, v in results.items():
                        color = theme.GREEN if v == "OK" or v == 0 else theme.YELLOW if isinstance(v, int) and v < 5 else theme.RED if v == "NEEDS_ATTENTION" else ""
                        print(f"  {k}: {color}{v}{theme.RESET}")
                    print()
                else:
                    print(theme.info("Adversarial testing not enabled.\n"))
                continue

            if cmd == "predict":
                if agent.predictor:
                    import numpy as np
                    momentum = agent.predictor.compute_momentum()
                    if momentum is not None:
                        print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Predictive Momentum{theme.RESET}")
                        print(f"  Magnitude: {np.linalg.norm(momentum):.4f}")
                        print(f"  Window:    {len(agent.predictor._recent_embeddings)} embeddings\n")
                    else:
                        print(theme.info("Momentum not yet computed (need 2+ turns).\n"))
                else:
                    print(theme.info("Predictive retrieval not enabled.\n"))
                continue

            if cmd == "plugins":
                if hasattr(agent, 'plugin_manager'):
                    plugins = agent.plugin_manager.list_plugins()
                    if plugins:
                        print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Loaded Plugins{theme.RESET}")
                        for p in plugins:
                            print(f"    {p['name']}: {p['description']}")
                    else:
                        print(theme.info("No plugins loaded."))
                    print()
                continue

            if cmd == "users":
                if hasattr(agent, 'user_manager'):
                    stats = await agent.user_manager.get_user_stats()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Users{theme.RESET}")
                    print(f"  Total users: {stats['total_users']}")
                    print(f"  Total interactions: {stats['total_interactions']}")
                    if stats['by_channel']:
                        for ch, count in stats['by_channel'].items():
                            print(f"    {ch}: {count}")
                    print()
                continue

            if cmd == "tools":
                names = agent.tool_registry.tool_names
                print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Registered Tools ({len(names)}){theme.RESET}")
                for name in sorted(names):
                    print(f"    {name}")
                print()
                continue

            if cmd == "scheduler":
                if hasattr(agent, 'scheduler'):
                    tasks = agent.scheduler.get_status()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Scheduled Tasks{theme.RESET}")
                    for t in tasks:
                        status = theme.GREEN + "ON" + theme.RESET if t['enabled'] else theme.RED + "OFF" + theme.RESET
                        print(f"    [{status}] {t['name']} (every {t['interval']}, runs: {t['runs']}, last: {t['last_run']})")
                    print()
                continue

            if cmd.startswith("export"):
                parts = cmd.split(maxsplit=1)
                path = parts[1] if len(parts) > 1 else "data/export.json"
                from .export import MemoryExporter
                exporter = MemoryExporter(agent.store)
                stats = await exporter.export_json(path)
                print(theme.success(f"Exported to {path}: {stats}\n"))
                continue

            if cmd == "traces" or cmd == "trace":
                if agent.tracer:
                    summary = await agent.tracer.get_session_summary()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Decision Traces{theme.RESET}")
                    print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                    print(f"  Events: {summary.get('events', 0)}")
                    print(f"  Turns traced: {summary.get('turns', 0)}")
                    total_ms = summary.get('total_duration_ms', 0)
                    print(f"  Total processing: {total_ms:.0f}ms")
                    if summary.get('phases'):
                        print(f"\n  Phase breakdown:")
                        for phase, info in summary['phases'].items():
                            print(f"    {phase}: {info['count']} events, {info['total_ms']:.0f}ms")
                    print()
                else:
                    print(theme.info("Decision tracing not initialized.\n"))
                continue

            if cmd.startswith("replay"):
                parts = cmd.split(maxsplit=1)
                if len(parts) < 2 or not parts[1].isdigit():
                    print(theme.info("Usage: replay <turn_number>\n"))
                    continue
                turn = int(parts[1])
                if agent.tracer:
                    replay = await agent.tracer.replay_turn(turn)
                    print(f"\n{replay}\n")
                else:
                    print(theme.info("Decision tracing not initialized.\n"))
                continue

            if cmd == "goals":
                if agent.goals:
                    summary = await agent.goals.get_summary()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Goals{theme.RESET}")
                    print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                    print(f"  {summary}\n")
                else:
                    print(theme.info("Goal tracker not initialized.\n"))
                continue

            if cmd == "graph":
                if agent.knowledge_graph:
                    summary = await agent.knowledge_graph.get_summary()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Knowledge Graph{theme.RESET}")
                    print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                    print(f"  {summary}\n")
                else:
                    print(theme.info("Knowledge graph not initialized.\n"))
                continue

            if cmd.startswith("graph "):
                entity_name = cmd.split(maxsplit=1)[1]
                if agent.knowledge_graph:
                    entity = await agent.knowledge_graph.get_entity(entity_name)
                    if entity:
                        print(f"\n  {theme.CYAN}{entity.name}{theme.RESET} ({entity.entity_type}) - {entity.mention_count} mentions")
                        for rel in entity.relations:
                            if "object" in rel:
                                print(f"    -> {rel['predicate']} -> {rel['object']}")
                            elif "subject" in rel:
                                print(f"    <- {rel['subject']} <- {rel['predicate']}")
                        print()
                    else:
                        print(theme.info(f"Entity '{entity_name}' not found.\n"))
                continue

            if cmd == "mood":
                if agent.emotional:
                    trend = agent.emotional.get_mood_trend()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Mood Trend{theme.RESET}")
                    print(f"  Dominant: {trend['dominant']}")
                    print(f"  Trend: {trend['trend']}")
                    print(f"  Stability: {trend['stability']}")
                    if trend.get('history'):
                        print(f"  Recent: {' -> '.join(trend['history'][-5:])}")
                    print()
                continue

            if cmd == "corrections":
                if agent.corrections:
                    corrections = await agent.corrections.get_recent_corrections(10)
                    stats = await agent.corrections.get_stats()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Learned Corrections ({stats['total_corrections']}){theme.RESET}")
                    for c in corrections:
                        print(f"    {c.rule}")
                    print()
                continue

            if cmd == "tags":
                if agent.tagger:
                    cloud = await agent.tagger.get_tag_cloud()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Topic Tags{theme.RESET}")
                    for tag, count in sorted(cloud.items(), key=lambda x: -x[1]):
                        bar = "#" * min(count, 20)
                        print(f"    {tag:12s} {bar} ({count})")
                    print()
                continue

            if cmd == "sync":
                if agent.obsidian_sync:
                    print(theme.info("Running Obsidian sync..."))
                    result = await agent.obsidian_sync.full_sync()
                    print(theme.success(f"Sync complete: {result}\n"))
                else:
                    print(theme.info("Obsidian sync not enabled. Set obsidian.enabled=true and configure vault_path.\n"))
                continue

            if cmd == "vault":
                if agent.obsidian_sync:
                    status = await agent.obsidian_sync.get_status()
                    print(f"\n  {theme.OWL_SMALL} {theme.CYAN}Obsidian Vault{theme.RESET}")
                    print(f"  {theme.DIM}{'-' * 40}{theme.RESET}")
                    print(f"  Path:           {status['vault_path']}")
                    print(f"  Mnemosyne root: {status['mnemosyne_root']}")
                    print(f"  Last sync:      {status['last_sync']}")
                    print(f"  Exported files: {status['exported_files']}")
                    print(f"  Inbox pending:  {status['inbox_pending']}")
                    print(f"  Total imported: {status['imported_total']}")
                    if agent._obsidian_watcher and agent._obsidian_watcher.is_running:
                        print(f"  Watcher:        {theme.GREEN}active{theme.RESET}")
                    else:
                        print(f"  Watcher:        {theme.DIM}inactive{theme.RESET}")
                    print()
                else:
                    print(theme.info("Obsidian sync not enabled.\n"))
                continue

            # --- Process user input ---
            try:
                if streaming:
                    sys.stdout.write(f"\n{theme.DIM}")
                    async for chunk in agent.process_stream(user_input):
                        try:
                            sys.stdout.write(chunk)
                        except UnicodeEncodeError:
                            sys.stdout.write(chunk.encode("ascii", errors="replace").decode("ascii"))
                        sys.stdout.flush()
                    sys.stdout.write(f"{theme.RESET}\n\n")
                    sys.stdout.flush()
                else:
                    response = await agent.process(user_input)
                    print(f"\n{theme.DIM}{response}{theme.RESET}\n")
            except Exception as e:
                logger.error(f"Error: {e}", exc_info=True)
                print(theme.error(str(e)))

    finally:
        await agent.shutdown()


def main():
    """Synchronous entry point."""
    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    asyncio.run(async_main(config_path))
