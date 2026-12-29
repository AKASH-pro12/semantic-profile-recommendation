# Hugging Face Spaces Docker image (preserves FastAPI + Streamlit architecture)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=127.0.0.1 \
    API_PORT=8000 \
    API_URL=http://127.0.0.1:8000 \
    PORT=7860 \
    ARTIFACTS_DIR=/app/artifacts

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user as expected by Hugging Face Spaces
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install runtime-only dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy application code, scripts, manifest, and startup entrypoint
COPY app.py artifact_manifest.json start.sh ./
COPY backend/ ./backend/
COPY scripts/ ./scripts/

RUN chmod +x /app/start.sh \
    && mkdir -p /app/artifacts \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${API_PORT:-8000}/" > /dev/null \
     && curl -fsS "http://127.0.0.1:${PORT:-7860}/_stcore/health" > /dev/null \
     || exit 1

CMD ["/app/start.sh"]
