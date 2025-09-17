"""Resolve runtime settings for the Streamlit app."""

import contextlib
import os

import streamlit as st


def get_api_base_url() -> str:
    """Return the API base URL, defaulting to local FastAPI dev server.

    Returns:
        str: The API base URL.
    """
    url = None
    with contextlib.suppress(Exception):
        url = st.secrets.get("API_BASE_URL")
    if not url:
        url = os.getenv("RAG_FRONTEND_API_BASE_URL")
    return (url or "http://localhost:5460/api/v1").rstrip("/")
