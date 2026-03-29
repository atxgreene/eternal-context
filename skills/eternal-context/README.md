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

Near-sentient hybrid AI agent with infinite persistent memory.

## Quick Start (Mac/Linux)

```bash
git clone https://github.com/atxgreene/eternal-context.git
cd eternal-context/skills/eternal-context
chmod +x setup.sh
./setup.sh
python3 -m eternalcontext
```

## Quick Start (Windows)

```powershell
git clone https://github.com/atxgreene/eternal-context.git
cd eternal-context\skills\eternal-context
pip install -r requirements.txt
python -m eternalcontext
```

## Prerequisites

1. **Python 3.10+** — https://python.org
2. **Ollama** — https://ollama.com
3. **A model** — `ollama pull qwen3:8b` (5.2GB, runs on 8GB RAM)

## What It Does

- Remembers everything across conversations (SQLite persistent memory)
- Wakes up each session with memories from previous sessions
- Learns your name, role, projects, and preferences over time
- Detects your mood and adapts its communication style
- Tracks your goals and checks in on progress
- Builds a knowledge graph of entities and relationships
- Routes between local models (fast) and cloud APIs (powerful)
- Streams responses token-by-token
- 11 built-in tools (file ops, shell, web fetch, code audit)
- 5 channel adapters (CLI, Telegram, Discord, Slack, REST API)
- Plugin system — drop Python files in `plugins/`
- Decision traces for full accountability

## REPL Commands

Type any of these at the `mnem>` prompt:

| Command | What it shows |
|---------|--------------|
| `memory` | Memory tier stats |
| `health` | Quality metrics |
| `identity` | Who the owl thinks you are |
| `goals` | Your tracked goals with progress bars |
| `graph` | Knowledge graph entities + relations |
| `mood` | Emotional trend analysis |
| `tools` | 11+ registered tools |
| `traces` | Decision event log |
| `replay 1` | Replay turn 1's full decision chain |
| `safety` | Security audit log |
| `export` | Export memory to JSON |
| `exit` | Save session + quit |

## Multi-Channel Server

```bash
# Set tokens for the channels you want
export TELEGRAM_BOT_TOKEN=your_token
export DISCORD_BOT_TOKEN=your_token

# Start all channels + REST API
python3 -m eternalcontext.server
```

REST API runs on port 8000 by default.

## Docker

```bash
cp .env.example .env   # Edit with your tokens
docker compose up -d
```

## Configuration

All settings in `config/default.yaml`. Every feature is independently toggleable:

```yaml
mnemosyne:
  session_continuity: { enabled: true }
  streaming: { enabled: true }
  reflection: { enabled: true }
  feedback: { enabled: true }
  forgetting: { enabled: true }
  # ... 20 feature toggles total
```

## Architecture

```
User -> Embed -> Predict -> SDI Select -> Route -> Generate -> Learn -> Respond
                                |
                   3-Tier Memory (SQLite)
                Tier 1: Working (4K tokens)
                Tier 2: Short-term (32K, compressed)
                Tier 3: Long-term (unlimited, anchors)
```

67 Python source files. ~15,000 lines. 18 unit tests.

## License

MIT
