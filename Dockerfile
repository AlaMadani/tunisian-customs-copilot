# Dockerfile
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /uvx /bin/

RUN useradd -m -u 1000 user
WORKDIR /app

ENV HOME=/home/user \
    PATH="/app/.venv/bin:/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    GRADIO_SERVER_NAME=0.0.0.0

COPY --chown=user:user pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=user:user src ./src
COPY --chown=user:user data ./data
COPY --chown=user:user app.py ./app.py

RUN uv sync --frozen --no-dev && chown -R user:user /app

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*'"]