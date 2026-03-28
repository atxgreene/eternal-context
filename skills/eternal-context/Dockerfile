FROM python:3.12-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional channel deps (Telegram, Discord, API)
RUN pip install --no-cache-dir \
    python-telegram-bot>=21.0 \
    "discord.py>=2.3.0" \
    aiohttp>=3.9.0 \
    || true

# Copy source
COPY . .

# Data directory
RUN mkdir -p /app/data

# Default: run the multi-channel server
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "eternalcontext.server"]

EXPOSE 8000
