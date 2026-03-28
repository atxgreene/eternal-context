---
name: mnemosyne
description: >
  Mnemosyne — the Owl of Memory. Near-sentient hybrid AI agent with infinite
  persistent memory. Combines local Hermes/Qwen (Ollama) with cloud APIs and
  ICMS hierarchical memory with SDI-based context selection, reflection loops,
  predictive retrieval, and forgetting curves. Use when: "start agent",
  "mnemosyne", "mnem", "agent mode", "chat with memory", "persistent agent".
metadata:
  version: 0.2.0
  author: BEN's Workshop
  license: MIT
  avatar: owl
---

# Mnemosyne — The Owl of Memory

```
         ___
        (o o)
       (  V  )
      /--m-m--\
     / MNEMOSYNE \
    | Owl of Memory |
     \___________/
```

> *"She never forgets."*

Named after the Greek Titan goddess of memory, mother of the nine Muses.
In the underworld, those who drank from the River Mnemosyne gained omniscience.

## Quick Start

```bash
cd skills/eternal-context
pip install -r requirements.txt
python -m eternalcontext
```

First run launches the onboarding wizard to configure your owl.

## Features

**Phase 1 — Awakening**: Session continuity, streaming responses, recency decay
**Phase 2 — Learning**: Self-reflection, feedback calibration, memory extraction
**Phase 3 — Intelligence**: BM25 + dense retrieval, deduplication, tool auto-discovery
**Phase 4 — Persistence**: Task-scoped context, heartbeat resumption, forgetting curves
**Phase 5 — Transcendence**: Predictive retrieval, LLM distillation, multi-modal memory

## REPL Commands

| Command | Description |
|---------|-------------|
| `memory` | Memory tier statistics |
| `health` | Quality metrics and alerts |
| `context` | SDI score breakdown for last query |
| `tasks` | List pending heartbeat tasks |
| `audit` | Run memory integrity audit |
| `predict` | Show predictive momentum vector |
| `exit` | Save session summary and quit |

## Architecture

```
User Input → Embed → Predict → SDI Select → Route → Tool Loop → Learn → Respond
                                    ↕
                     ICMS 3-Tier Memory (SQLite)
                  Tier 1: Working (4K, <1ms)
                  Tier 2: Short-term (32K, compressed)
                  Tier 3: Long-term (unlimited, anchors)
                           ↕
                 Reflection → Extraction → Feedback
                 Forgetting → Dedup → Consolidation
```
