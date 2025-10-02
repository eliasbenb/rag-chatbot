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

    refresh_metrics = st.sidebar.button("↻ Refresh evaluation metrics")
    metrics = st.session_state.get("available_metrics")

    if metrics is None or refresh_metrics:
        try:
            metrics = state.client.list_metrics()
        except Exception:
            metrics = []
        st.session_state["available_metrics"] = metrics

    st.sidebar.subheader("Evaluation metrics")
    if metrics:
        options = {metric.key: metric for metric in metrics}
        default_selection = st.session_state.get("selected_metrics")
        if default_selection is None:
            default_selection = [metric.key for metric in metrics]
        selection = st.sidebar.multiselect(
            "Choose metrics",
            options=list(options.keys()),
            default=default_selection,
            format_func=lambda key: options[key].name,
        )
        st.session_state["selected_metrics"] = selection
        st.sidebar.caption(
            "Evaluations use the selected metrics and run entirely via an LLM judge."
        )
    else:
        st.sidebar.caption(
            "Evaluation metrics are unavailable. Check backend connectivity "
            "or refresh later."
        )
