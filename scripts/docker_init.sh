#!/usr/bin/env bash

set -euo pipefail

cmd="${1:-api}"
shift || true

kill_children() {
    trap - SIGINT SIGTERM
    [ -n "${api_pid:-}" ] && kill -TERM "$api_pid" 2>/dev/null || true
    [ -n "${frontend_pid:-}" ] && kill -TERM "$frontend_pid" 2>/dev/null || true
}

case "$cmd" in
    api)
        exec uv run uvicorn main:app --host "${RAG_WEB_HOST:-0.0.0.0}" --port "${RAG_WEB_PORT:-5460}"
        ;;
    frontend)
        exec streamlit run main_st.py \
            --server.port "${STREAMLIT_SERVER_PORT:-8501}" \
            --server.address "0.0.0.0"
        ;;
    both)
        uv run uvicorn main:app --host "${RAG_WEB_HOST:-0.0.0.0}" --port "${RAG_WEB_PORT:-5460}" &
        api_pid=$!

        uv run streamlit run main_st.py \
            --server.port "${STREAMLIT_SERVER_PORT:-8501}" \
            --server.address "0.0.0.0" &
        frontend_pid=$!

        trap 'kill_children' SIGINT SIGTERM

        wait -n "$api_pid" "$frontend_pid"
        rc=$?

        kill_children
        wait || true

        exit $rc
        ;;
    *)
        exec "$cmd" "$@"
        ;;
esac
