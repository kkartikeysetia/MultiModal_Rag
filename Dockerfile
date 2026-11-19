FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

COPY src/ ./src/
COPY watcher.py ./watcher.py

ENV QDRANT_URL=http://qdrant:6333
ENV COLLECTION_NAME=multimodal_documents
ENV GEMINI_EMBEDDING_MODEL=gemini-embedding-2
ENV GEMINI_GENERATION_MODEL=gemini-3.5-flash-lite
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8080
CMD ["uvicorn", "src.generation_service.app:app", "--host", "0.0.0.0", "--port", "8080"]
