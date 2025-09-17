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

    st.divider()

    with st.expander("Manage ingested data", expanded=True):
        col_a, col_b = st.columns([2, 1])
        with col_a:
            if st.button("Refresh list", use_container_width=True):
                st.session_state.pop("ingest_list_cache", None)
        with col_b:
            if st.button("Delete ALL", type="primary", use_container_width=True):
                if st.session_state.get("confirm_delete_all"):
                    with st.spinner("Deleting all chunks..."):
                        try:
                            r = client.delete_all()
                        except Exception as e:
                            st.error(f"Failed to delete all: {e}")
                        else:
                            st.success(f"Deleted {r.deleted} chunk(s)")
                            st.session_state.pop("ingest_list_cache", None)
                    st.session_state["confirm_delete_all"] = False
                else:
                    st.warning(
                        "Click 'Delete ALL' again to confirm deleting the entire index."
                    )
                    st.session_state["confirm_delete_all"] = True

        # Fetch list with simple cache to avoid repeated calls during reruns
        items = st.session_state.get("ingest_list_cache")
        if items is None:
            try:
                resp = client.list_ingests()
                items = resp.items
                st.session_state["ingest_list_cache"] = items
            except Exception as e:
                st.error(f"Failed to fetch ingests: {e}")
                items = []

        if not items:
            st.info("No ingested data found.")
            return

        for item in items:
            cols = st.columns([6, 2, 1, 1])
            with cols[0]:
                st.code(item.source, language="text")
                if getattr(item, "uri", None):
                    st.markdown(f"[Open]({item.uri})", help="Open the original file")
            with cols[1]:
                st.caption(f"{item.count} chunk(s)")
            with cols[2]:
                if st.button("Delete", key=f"del-{item.source}"):
                    with st.spinner(f"Deleting '{item.source}'..."):
                        try:
                            r = client.delete_by_source(item.source)
                        except Exception as e:
                            st.error(f"Failed to delete '{item.source}': {e}")
                        else:
                            st.success(f"Deleted {r.deleted} chunk(s)")
                            st.session_state.pop("ingest_list_cache", None)
            with cols[3]:
                exists = False
                try:
                    exists = Path(item.source).exists()
                except Exception:
                    exists = False
                st.caption("exists" if exists else "missing")
