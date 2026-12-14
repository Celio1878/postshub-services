FROM nvidia/cuda:13.5.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:/root/.local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /usr/local/bin/

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv python install 3.12 && uv sync --frozen --no-dev --no-install-project

COPY app ./app
RUN uv sync --frozen --no-dev && chown -R appuser:appuser /app

USER appuser
EXPOSE 8010

CMD ["uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8010"]
