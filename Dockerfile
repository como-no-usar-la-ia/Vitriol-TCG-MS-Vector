FROM python:3.11-slim

# Defaults: docker-compose (context: project root). CI: --build-arg SVC=. --build-arg PKGS=vendor
ARG SVC=microservices/vector
ARG PKGS=packages

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy shared packages source
COPY ${PKGS}/mtcg-common/src/mtcg_common /app/mtcg_common/
COPY ${PKGS}/events/src/mtcg_events /app/mtcg_events/
COPY ${PKGS}/mtcg-nats-common/src/mtcg_nats_common /app/mtcg_nats_common/

# Copy service source
COPY ${SVC}/src/vector_service /app/vector_service/

# Copy pyproject.toml for reference
COPY ${SVC}/pyproject.toml /tmp/pyproject.toml

# Install PyTorch CPU-only first (smaller image)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
RUN pip install --no-cache-dir \
    fastapi uvicorn sqlalchemy asyncpg pgvector nats-py httpx \
    pydantic pydantic-settings python-dotenv click prometheus-client structlog \
    sentence-transformers

# Set PYTHONPATH
ENV PYTHONPATH=/app

# Create non-root user and cache directory
RUN useradd -m -u 1000 vector && \
    mkdir -p /app/.cache/huggingface && \
    chown -R vector:vector /app

USER vector

# HuggingFace cache
ENV HF_HOME=/app/.cache/huggingface

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8006/health')"

# Default command
CMD ["python", "-m", "vector_service.main", "serve"]
