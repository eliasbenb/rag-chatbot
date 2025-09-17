"""Sidebar component."""

import streamlit as st

from frontend.api.client import ApiClient
from frontend.types import AppState

__all__ = ["render_sidebar"]


def _render_health_badge(client: ApiClient) -> None:
    """Display a health status badge of the backend in the sidebar."""
    ok = False
    try:
        resp = client.health()
        ok = resp.status == "ok"
    except Exception:
        ok = False

    status = "✅ Backend: healthy" if ok else "🟥 Backend: unreachable"
    st.sidebar.caption(status)


def render_sidebar(state: AppState) -> None:
    """Render the sidebar.

    Args:
        state (AppState): The application state.
    """
    st.sidebar.header("Settings")
    st.sidebar.write("API base URL")
    st.sidebar.code(state.api_base_url, language="text")

    state.show_context = st.sidebar.toggle("Show retrieved context", value=True)

    st.sidebar.divider()
    _render_health_badge(state.client)

    st.sidebar.divider()
