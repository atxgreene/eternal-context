#!/usr/bin/env bash
# Mnemosyne Setup — clone, install, run on any machine (Mac/Linux/Windows)
set -e

echo ""
echo "         ___"
echo "        (o o)"
echo "       (  V  )"
echo "      /--m-m--\\"
echo "     / MNEMOSYNE \\"
echo "    | Owl of Memory |"
echo "     \\___________/"
echo ""
echo "Setting up Mnemosyne..."
echo ""

# Check Python
if ! command -v python3 &> /dev/null && ! command -v python &> /dev/null; then
    echo "ERROR: Python 3.10+ required. Install from https://python.org"
    exit 1
fi

PYTHON=$(command -v python3 || command -v python)
echo "[1/4] Python: $($PYTHON --version)"

# Check Ollama
if command -v ollama &> /dev/null; then
    echo "[2/4] Ollama: installed"

    # Check if qwen3:8b is available
    if ollama list 2>/dev/null | grep -q "qwen3:8b"; then
        echo "       qwen3:8b: ready"
    else
        echo "       Pulling qwen3:8b (5.2GB, one-time download)..."
        ollama pull qwen3:8b
    fi
else
    echo "[2/4] Ollama: NOT INSTALLED"
    echo ""
    echo "  Install Ollama first:"
    echo "    Mac:   brew install ollama"
    echo "    Linux: curl -fsSL https://ollama.com/install.sh | sh"
    echo "    Win:   https://ollama.com/download"
    echo ""
    echo "  Then run: ollama pull qwen3:8b"
    echo "  Then re-run this script."
    exit 1
fi

# Install Python dependencies
echo "[3/4] Installing Python dependencies..."
$PYTHON -m pip install -r requirements.txt --quiet 2>&1 | tail -1

# Create data directory
mkdir -p data

# Done
echo "[4/4] Setup complete!"
echo ""
echo "Run Mnemosyne:"
echo "  $PYTHON -m eternalcontext              # CLI (interactive)"
echo "  $PYTHON -m eternalcontext.server       # Multi-channel server"
echo ""
echo "First run will download the embedding model (~90MB, one-time)."
echo ""
echo "Optional environment variables:"
echo "  TELEGRAM_BOT_TOKEN=...     # Telegram bot"
echo "  DISCORD_BOT_TOKEN=...      # Discord bot"
echo "  SLACK_BOT_TOKEN=...        # Slack bot"
echo "  SLACK_APP_TOKEN=...        # Slack app"
echo "  ANTHROPIC_API_KEY=...      # Claude cloud fallback"
echo "  GOOGLE_API_KEY=...         # Gemini cloud fallback"
echo ""
echo "The owl is ready. Run: $PYTHON -m eternalcontext"
