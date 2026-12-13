# MENSURA Platform Expansion Container Image (Non-Root, Multi-Stage)
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN groupadd --system mensura && useradd --system --gid mensura --create-home mensura

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --upgrade pip && pip install ".[api]" && mkdir -p /data && chown -R mensura:mensura /app /data

USER mensura
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["mensura", "serve", "--host", "0.0.0.0", "--port", "8000"]
