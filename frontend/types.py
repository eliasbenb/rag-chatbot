"""Reusable types."""

from dataclasses import dataclass

from frontend.api.client import ApiClient

__all__ = ["AppState"]


@dataclass
class AppState:
    """Holds runtime state for the Streamlit app."""

    api_base_url: str
    client: ApiClient
    show_context: bool
