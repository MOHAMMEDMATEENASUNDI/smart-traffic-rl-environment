# ── TrafficRL Dockerfile — HuggingFace Spaces Compatible ──────────────────
#
# HF Spaces Docker requirements:
#   - Must listen on port 7860
#   - Must run as non-root user (uid 1000)
#   - CMD must start the server (not a one-shot script)
#
# Build:
#   docker build -t traffic-rl .
#
# Run locally:
#   docker run --rm -p 7860:7860 traffic-rl
#
# Test:
#   curl -X POST http://localhost:7860/reset
#   curl -X POST http://localhost:7860/step -H "Content-Type: application/json" -d '{"action":0}'
#   curl http://localhost:7860/state
#   curl http://localhost:7860/health
# ──────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Metadata
LABEL maintainer="Mateen-AI"
LABEL description="TrafficRL — OpenEnv Smart Traffic Light Control"

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ── Create non-root user (HF Spaces requirement) ──────────────────────────
RUN useradd -m -u 1000 appuser
WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────
COPY environment.py  .
COPY server.py       .
COPY inference.py    .
COPY openenv.yaml    .
COPY reward.py       .
COPY grader.py       .
COPY agent.py        .
COPY simulate.py     .
COPY llm_scorer.py   .

# Copy demo HTML if present (optional, served at /)
COPY traffic-rl.html . 2>/dev/null || true

# Copy pre-trained Q-table if present
COPY q_table.json . 2>/dev/null || true

# Set ownership
RUN chown -R appuser:appuser /app
USER appuser

# ── Environment variables ─────────────────────────────────────────────────
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=7860

# ── Expose port ───────────────────────────────────────────────────────────
EXPOSE 7860

# ── Health check ──────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:7860/health || exit 1

# ── Start FastAPI server via uvicorn ──────────────────────────────────────
# --workers 1  : single worker (stateful env, no shared memory)
# --timeout-keep-alive 75 : keep connections alive for HF proxy
CMD ["python", "-m", "uvicorn", "server:app", \
     "--host", "0.0.0.0", \
     "--port", "7860", \
     "--workers", "1", \
     "--timeout-keep-alive", "75", \
     "--log-level", "info"]
