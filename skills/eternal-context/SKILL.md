---
name: eternal-context
description: >
  Hybrid AI agent with infinite persistent memory. Combines local Hermes 3 (Ollama)
  with cloud APIs (Anthropic, Gemini) and ICMS hierarchical memory with SDI-based
  context selection. Use when: "start agent", "eternal context", "agent mode",
  "chat with memory", "persistent agent".
metadata:
  version: 0.1.0
  author: BEN's Workshop
  license: MIT
---

# EternalContext Agent

A hybrid AI agent that never forgets. Combines:

- **Hermes 3** (local via Ollama) for fast routing and tool calling
- **Cloud APIs** (Claude, Gemini) for complex reasoning
- **ICMS Memory** — three-tier hierarchical memory with SDI-based context selection

## Quick Start

```bash
cd skills/eternal-context
pip install -r requirements.txt
python -m eternalcontext
```

## Commands

- `python -m eternalcontext` — Start the agent REPL
- Type `memory` — Show memory tier stats
- Type `health` — Show quality metrics
- Type `exit` — Quit

## Architecture

```
User Input → Embed → SDI Context Select → Route (Local/Cloud) → Tool Loop → Store → Respond
                                    ↕
                        ICMS 3-Tier Memory (SQLite)
                     Tier1: Working (4K, <1ms)
                     Tier2: Short-term (32K, compressed)
                     Tier3: Long-term (unlimited, anchors)
```
