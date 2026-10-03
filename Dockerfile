FROM python:3.11-slim

# Defaults: docker-compose (context: project root). CI: --build-arg SVC=. --build-arg PKGS=vendor
ARG SVC=microservices/vector
ARG PKGS=packages

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Paquetes compartidos: pyproject + README + src para instalarlos con pip.
# Las dependencias viven en cada pyproject — nada de listas manuales de pip
# (lección VIT-63: la lista manual divergía y crasheaba en prod con CI verde).
COPY ${PKGS}/mtcg-common/pyproject.toml ${PKGS}/mtcg-common/README.md /app/vendor/mtcg-common/
COPY ${PKGS}/mtcg-common/src/ /app/vendor/mtcg-common/src/
COPY ${PKGS}/events/pyproject.toml ${PKGS}/events/README.md /app/vendor/mtcg-events/
COPY ${PKGS}/events/src/ /app/vendor/mtcg-events/src/
COPY ${PKGS}/mtcg-nats-common/pyproject.toml ${PKGS}/mtcg-nats-common/README.md /app/vendor/mtcg-nats-common/
COPY ${PKGS}/mtcg-nats-common/src/ /app/vendor/mtcg-nats-common/src/

# Servicio: pyproject.toml como única fuente de dependencias
COPY ${SVC}/pyproject.toml ${SVC}/README.md /app/svc/
COPY ${SVC}/src/ /app/svc/src/

# torch primero desde el index CPU: la wheel de PyPI arrastra CUDA (multi-GB)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Paquetes locales en un solo comando (mtcg-nats-common depende de mtcg-events)
# y luego el servicio: pip resuelve todo el grafo desde los pyprojects
RUN pip install --no-cache-dir \
    /app/vendor/mtcg-common \
    /app/vendor/mtcg-events \
    /app/vendor/mtcg-nats-common \
    && pip install --no-cache-dir /app/svc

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
