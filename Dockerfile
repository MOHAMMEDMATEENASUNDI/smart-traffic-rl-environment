# Dockerfile — TrafficRL (OpenEnv compliant, HuggingFace Spaces compatible)
# Listens on port 7860, runs as non-root user uid=1000

FROM python:3.11-slim

LABEL maintainer="Mateen-AI"
LABEL description="TrafficRL — OpenEnv Smart Traffic Light Control"

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (HF Spaces requirement)
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir "openenv-core>=0.2.0"

# Copy all project files
COPY environment.py  .
COPY server.py       .
COPY inference.py    .
COPY openenv.yaml    .
COPY reward.py       .
COPY grader.py       .
COPY agent.py        .
COPY simulate.py     .
COPY llm_scorer.py   .
COPY pyproject.toml  .

# Copy server/ package (contains app.py with main())
COPY server/ ./server/

# Optional files (don't fail if missing)
COPY traffic-rl.html . 2>/dev/null || true
COPY q_table.json    . 2>/dev/null || true
COPY uv.lock         . 2>/dev/null || true

RUN chown -R appuser:appuser /app
USER appuser

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=7860

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:7860/health || exit 1

# Entry point uses server/app.py:main() — satisfies openenv validate
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
