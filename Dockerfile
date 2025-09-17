FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONPATH=/opt/venv/lib/python3.13/site-packages \
    PYTHONUNBUFFERED=1 \
    RAG_CHROMA_PERSIST_DIR=/config/chroma \
    RAG_UPLOADS_DIR=/config/uploads \
    RAG_WEB_HOST=0.0.0.0 \
    RAG_WEB_PORT=5460 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    TRANSFORMERS_CACHE=/cache/huggingface \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never

RUN --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

COPY . /app
COPY scripts/docker_init.sh /init

WORKDIR /app

RUN mkdir -p /config/chroma /cache/huggingface

VOLUME ["/config", "/cache/huggingface"]

EXPOSE 5460 8501

ENTRYPOINT ["/init"]
CMD ["both"]
