"""Onboarding Wizard — first-run setup for Mnemosyne."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from . import theme


async def check_first_run(data_dir: Path) -> bool:
    """Check if this is the first run (no marker file)."""
    marker = data_dir / theme.FIRST_RUN_MARKER
    return not marker.exists()


async def mark_initialized(data_dir: Path):
    """Create the first-run marker file."""
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / theme.FIRST_RUN_MARKER).touch()


def _input(prompt: str) -> str:
    """Sync input wrapper."""
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return ""


async def run_onboarding(config_path: Path) -> dict:
    """Interactive onboarding wizard. Returns config overrides."""
    # Skip wizard if input is piped (non-interactive)
    if not sys.stdin.isatty():
        return {}

    print(theme.ONBOARDING_WELCOME)

    overrides = {}

    # Step 1: Name
    print(theme.header("Step 1/5 — Who are you?"))
    name = await asyncio.get_event_loop().run_in_executor(
        None, lambda: _input(f"  {theme.prompt_arrow()}Your name: ")
    )
    if name:
        overrides["user_name"] = name
        print(theme.success(f"Hello, {name}!"))
    else:
        overrides["user_name"] = "User"
        print(theme.info("No name provided — you can set it later."))

    # Step 2: Local Model
    print(theme.header("Step 2/5 — Local Model (Ollama)"))
    print(theme.info("Mnemosyne uses a local LLM via Ollama for fast responses."))
    print(theme.info("Checking Ollama availability..."))

    ollama_available = False
    available_models = []
    try:
        import ollama
        client = ollama.Client()
        models_list = client.list()
        available_models = [m.model for m in models_list.models] if hasattr(models_list, "models") else []
        ollama_available = True
    except Exception:
        pass

    if ollama_available and available_models:
        print(theme.success(f"Ollama is running with {len(available_models)} models:"))
        for i, m in enumerate(available_models[:10], 1):
            print(f"    {theme.CYAN}{i}.{theme.RESET} {m}")

        choice = await asyncio.get_event_loop().run_in_executor(
            None, lambda: _input(f"\n  {theme.prompt_arrow()}Choose model number (or enter name) [{available_models[0]}]: ")
        )
        if choice.isdigit() and 1 <= int(choice) <= len(available_models):
            overrides["local_model"] = available_models[int(choice) - 1]
        elif choice:
            overrides["local_model"] = choice
        else:
            overrides["local_model"] = available_models[0]
        print(theme.success(f"Using: {overrides['local_model']}"))

    elif ollama_available:
        print(theme.warning("Ollama is running but no models installed."))
        print(theme.info("Recommended: ollama pull hermes3:8b"))
        print(theme.info("Or: ollama pull qwen3:8b (lighter alternative)"))
        model = await asyncio.get_event_loop().run_in_executor(
            None, lambda: _input(f"\n  {theme.prompt_arrow()}Model to use [hermes3:8b]: ")
        )
        overrides["local_model"] = model or "hermes3:8b"
    else:
        print(theme.error("Ollama not found. Install from https://ollama.com"))
        print(theme.info("Mnemosyne will fall back to cloud APIs."))
        overrides["local_model"] = "hermes3:8b"

    # Step 3: Cloud API Keys
    print(theme.header("Step 3/5 — Cloud APIs (optional fallback)"))
    print(theme.info("Cloud APIs handle complex reasoning when local model can't."))
    print(theme.info("Set API keys as environment variables:"))

    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
    has_google = bool(os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))

    if has_anthropic:
        print(theme.success("ANTHROPIC_API_KEY detected"))
    else:
        print(theme.warning("ANTHROPIC_API_KEY not set (export ANTHROPIC_API_KEY=sk-...)"))

    if has_google:
        print(theme.success("GOOGLE_API_KEY detected"))
    else:
        print(theme.warning("GOOGLE_API_KEY not set"))

    if not has_anthropic and not has_google:
        print(theme.info("\nNo cloud APIs — the owl will rely on local models only."))
        print(theme.info("This is fine! You can add API keys later."))

    # Step 4: Memory Settings
    print(theme.header("Step 4/5 — Memory Personality"))
    print(theme.info("How should the owl manage her memory?"))
    print(f"    {theme.CYAN}1.{theme.RESET} Elephant — remember everything, forget slowly (default)")
    print(f"    {theme.CYAN}2.{theme.RESET} Focused — aggressive forgetting, keep only what's used")
    print(f"    {theme.CYAN}3.{theme.RESET} Minimal — small memory footprint, fast and lean")

    mem_choice = await asyncio.get_event_loop().run_in_executor(
        None, lambda: _input(f"\n  {theme.prompt_arrow()}Choice [1]: ")
    )

    if mem_choice == "2":
        overrides["memory_profile"] = "focused"
        overrides["forgetting_half_life"] = 8.0
        overrides["tier1_tokens"] = 2000
        print(theme.success("Focused mode — the owl keeps only what matters."))
    elif mem_choice == "3":
        overrides["memory_profile"] = "minimal"
        overrides["forgetting_half_life"] = 4.0
        overrides["tier1_tokens"] = 1000
        overrides["context_budget"] = 1500
        print(theme.success("Minimal mode — lean and fast."))
    else:
        overrides["memory_profile"] = "elephant"
        print(theme.success("Elephant mode — the owl never forgets."))

    # Step 5: Streaming
    print(theme.header("Step 5/5 — Response Style"))
    print(f"    {theme.CYAN}1.{theme.RESET} Streaming — words flow as they're generated (default)")
    print(f"    {theme.CYAN}2.{theme.RESET} Complete — wait for full response, then display")

    stream_choice = await asyncio.get_event_loop().run_in_executor(
        None, lambda: _input(f"\n  {theme.prompt_arrow()}Choice [1]: ")
    )
    overrides["streaming"] = stream_choice != "2"
    if overrides["streaming"]:
        print(theme.success("Streaming enabled — thoughts flow in real-time."))
    else:
        print(theme.success("Complete mode — patience yields full responses."))

    # Done
    print(f"""
{theme.MAGENTA}================================================================{theme.RESET}
{theme.OWL_HAPPY}
{theme.CYAN}{theme.BOLD}  Setup complete!{theme.RESET}

{theme.info(f"Name: {overrides.get('user_name', 'User')}")}
{theme.info(f"Model: {overrides.get('local_model', 'hermes3:8b')}")}
{theme.info(f"Memory: {overrides.get('memory_profile', 'elephant')}")}
{theme.info(f"Streaming: {'on' if overrides.get('streaming', True) else 'off'}")}
{theme.info(f"Cloud: {'Anthropic ' if has_anthropic else ''}{'Gemini ' if has_google else ''}{'(none)' if not has_anthropic and not has_google else ''}")}

{theme.DIM}  Your preferences are saved. The owl is ready.{theme.RESET}
{theme.MAGENTA}================================================================{theme.RESET}
""")

    return overrides


def apply_overrides(config, overrides: dict):
    """Apply onboarding overrides to a Config object."""
    if "local_model" in overrides:
        config.models.local.model = overrides["local_model"]

    if "streaming" in overrides:
        config.mnemosyne.streaming.enabled = overrides["streaming"]

    if "tier1_tokens" in overrides:
        config.memory.tier1.max_tokens = overrides["tier1_tokens"]

    if "context_budget" in overrides:
        config.sdi.context_budget_tokens = overrides["context_budget"]

    if "forgetting_half_life" in overrides:
        config.mnemosyne.forgetting.base_half_life_hours = overrides["forgetting_half_life"]

    # Store user name in a way the agent can use
    if "user_name" in overrides:
        config._user_name = overrides["user_name"]
