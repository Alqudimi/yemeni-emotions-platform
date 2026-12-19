# Yemeni Emotions Platform — production image
# Multi-stage: builder installs wheels, runtime stays slim.

FROM python:3.12-slim AS builder
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential g++ git curl \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# CPU torch keeps the image small; swap the index for CUDA deployments.
RUN pip install --prefix=/install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --prefix=/install -r requirements.txt

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DJANGO_SETTINGS_MODULE=config.settings.prod
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash yemeni
COPY --from=builder /install /usr/local
COPY . /app/
RUN mkdir -p /app/var/models /app/var/static && chown -R yemeni:yemeni /app
USER yemeni
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fs http://localhost:8000/healthz/ || exit 1
ENTRYPOINT ["/app/deploy/entrypoint.sh"]
