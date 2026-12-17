# syntax=docker/dockerfile:1.7
# Multi-stage Dockerfile for Morel Personal AI Appliance
# Default target builds a lean CPU / Ollama / llama.cpp Linux image.
# For NVIDIA CUDA + PEFT 4-bit QLoRA Dreaming, build with:
#   docker build --build-arg BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04 --build-arg MOREL_EXTRA=cuda -t morel:cuda .

ARG BASE_IMAGE=python:3.12-slim

# Stage 1: Build bundled Web / Mobile PWA frontend
FROM oven/bun:1-alpine AS web-builder
WORKDIR /build/web
COPY web/package.json web/bun.lock* web/package-lock.json* ./
RUN bun install --frozen-lockfile 2>/dev/null || bun install
COPY web/ ./
RUN bun run build

# Stage 2: Runtime Morel daemon + Python environment
FROM ${BASE_IMAGE} AS runtime
ARG MOREL_EXTRA=

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MOREL_HOME=/data/morel \
    HF_HOME=/data/huggingface \
    PATH="/opt/morel/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      python3 \
      python3-venv \
      tini \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast reproducible Python dependency resolution
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

WORKDIR /opt/morel
COPY pyproject.toml README.md ./
COPY morel/ ./morel/
COPY --from=web-builder /build/web/dist ./web/dist

RUN uv venv --python python3 /opt/morel/.venv \
    && if [ -n "$MOREL_EXTRA" ]; then \
         uv pip install --python /opt/morel/.venv/bin/python --no-cache ".[${MOREL_EXTRA}]"; \
       else \
         uv pip install --python /opt/morel/.venv/bin/python --no-cache .; \
       fi

RUN mkdir -p /data/morel /data/huggingface
VOLUME ["/data/morel", "/data/huggingface"]

EXPOSE 7474

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:7474/api/status >/dev/null || exit 1

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["morel", "up", "--port", "7474", "--lan"]
