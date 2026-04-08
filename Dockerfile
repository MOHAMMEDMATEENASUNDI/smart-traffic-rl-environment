# ── TrafficRL Dockerfile ───────────────────────────────────────────────────
# Builds a Python 3.11 container that installs dependencies and
# runs the full simulation (train + evaluate + compare).
#
# Build:
#   docker build -t traffic-rl .
#
# Run (default — no LLM):
#   docker run --rm traffic-rl
#
# Run with OpenAI scoring:
#   docker run --rm -e OPENAI_API_KEY=sk-... traffic-rl
#
# Run with Anthropic scoring:
#   docker run --rm -e ANTHROPIC_API_KEY=sk-ant-... traffic-rl
#
# Custom flags:
#   docker run --rm traffic-rl python simulate.py --train 500 --eval 30
# ──────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Metadata
LABEL maintainer="TrafficRL"
LABEL description="Smart Traffic Light Control — Mini RL Environment"

# System deps (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Working directory
WORKDIR /app

# Install Python dependencies first (leverages Docker layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY environment.py .
COPY reward.py      .
COPY agent.py       .
COPY grader.py      .
COPY llm_scorer.py  .
COPY simulate.py    .

# Create demo directory (HTML doesn't need to run in Docker)
RUN mkdir -p demo

# Environment variable defaults (can be overridden at docker run)
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Default command: train 300 eps, evaluate 20 eps, skip LLM (no key in container)
# Override at runtime: docker run traffic-rl python simulate.py --train 500 --eval 30
CMD ["python", "simulate.py", "--train", "300", "--eval", "20", "--no-llm"]
