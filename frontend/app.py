"""Streamlit frontend for the RAG Chatbot."""

import streamlit as st

from frontend.api.client import ApiClient
from frontend.components.chat import render_chat
from frontend.components.ingestion import render_ingestion
from frontend.components.sidebar import render_sidebar
from frontend.types import AppState
from frontend.utils.settings import get_api_base_url
from src.routes.api.v1.chat import ChatResponse

__all__ = ["render_app"]


def _handle_user_message(client: ApiClient, prompt: str) -> ChatResponse | None:
    """Send a chat request and return the response or None on failure."""
    with st.spinner("Thinking..."):
        try:
            return client.chat(prompt)
        except Exception as e:
            st.error(f"Chat request failed: {e}")
            return None


def render_app() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title="RAG Chatbot",
        page_icon="material/forum",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.session_state.setdefault("messages", [])

    api_base_url = get_api_base_url()
    client = ApiClient(base_url=api_base_url)
    state = AppState(api_base_url=api_base_url, client=client, show_context=True)

    render_sidebar(state)

    tabs = st.tabs(["💬 Chat", "📥 Ingest"])

    with tabs[0]:  # Chat UI
        user_input = render_chat(state.client, state.show_context)
        if user_input:
            _handle_user_message(state.client, user_input)

    with tabs[1]:  # Ingestion UI
        render_ingestion(state.client)
