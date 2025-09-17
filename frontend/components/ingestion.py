"""Ingestion UI component."""

import contextlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

from frontend.api.client import ApiClient

__all__ = ["render_ingestion"]


def render_ingestion(client: ApiClient) -> None:
    """Render the ingestion tab with text and file upload forms.

    Args:
        client (ApiClient): The API client to use for ingestion requests.
    """
    st.subheader("Ingest Data")

    with st.expander("Paste text", expanded=True):
        text = st.text_area(
            "Text to ingest",
            placeholder="Paste any useful content to add to the knowledge base...",
            height=160,
        )

        col1, _ = st.columns([1, 5])
        with col1:
            if st.button("Ingest text", use_container_width=True, disabled=not text):
                with st.spinner("Ingesting text..."):
                    try:
                        r = client.ingest_text(text)
                    except Exception as e:
                        st.error(f"Failed to ingest text: {e}")
                    else:
                        st.success(f"Added {r.chunks_added} chunk(s)")

    with st.expander("Upload file", expanded=True):
        file = st.file_uploader(
            "Upload a document",
            type=["pdf", "txt"],
            accept_multiple_files=False,
        )

        if file is not None:
            suffix = Path(file.name).suffix
            with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file.getvalue())
                tmp_path = Path(tmp.name)

            try:
                with st.spinner("Ingesting file..."):
                    r = client.ingest_file(tmp_path)
                    st.success(f"Added {r.chunks_added} chunk(s)")
            except Exception as e:
                st.error(f"Failed to ingest file: {e}")
            finally:
                with contextlib.suppress(Exception):
                    tmp_path.unlink(missing_ok=True)
