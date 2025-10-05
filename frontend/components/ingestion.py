"""Ingestion UI component."""

import contextlib
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st

from frontend.api.client import ApiClient
from src.config.settings import get_settings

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
            type=["pdf", "txt","docx", "html", "htm"],
            accept_multiple_files=False,
            key=f"file_uploader_{st.session_state.get('file_uploader_key', 0)}",
        )

        if file is not None:
            # Check if this file was already processed in this session
            file_key = f"processed_{file.name}_{file.size}_{hash(file.getvalue())}"
            if file_key in st.session_state:
                st.info(
                    f"File '{file.name}' has already been processed in this session. Delete the chunks first if you want to re-upload."
                )
            else:
                # Mark file as being processed
                st.session_state[file_key] = True

                # Set upload timestamp
                from datetime import datetime

                st.session_state["upload_timestamp"] = datetime.now().strftime(
                    "%H:%M:%S"
                )

                suffix = Path(file.name).suffix
                with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(file.getvalue())
                    tmp_path = Path(tmp.name)

                try:
                    with st.spinner("Ingesting file..."):
                        # Pass the original filename to use as source name
                        r = client.ingest_file(tmp_path, original_name=file.name)
                        st.success(f"Added {r.chunks_added} chunk(s)")
                        # Clear cache to refresh the ingested data list
                        st.session_state.pop("ingest_list_cache", None)
                        # Add to uploaded documents list
                        if "uploaded_documents" not in st.session_state:
                            st.session_state["uploaded_documents"] = []
                        st.session_state["uploaded_documents"].append(
                            {
                                "name": file.name,
                                "chunks": r.chunks_added,
                                "timestamp": st.session_state.get(
                                    "upload_timestamp", "Unknown"
                                ),
                            }
                        )
                        # Clear the file uploader by using a unique key
                        st.session_state["file_uploader_key"] = (
                            st.session_state.get("file_uploader_key", 0) + 1
                        )
                        # Add a small delay to let users see the success message
                        time.sleep(1.5)
                        # Force a rerun to immediately show the updated list
                        st.rerun()
                except Exception as e:
                    st.error(f"Failed to ingest file: {e}")
                    # Remove the processing flag on error so user can retry
                    st.session_state.pop(file_key, None)
                finally:
                    with contextlib.suppress(Exception):
                        tmp_path.unlink(missing_ok=True)

    # Show uploaded documents in this session
    uploaded_docs = st.session_state.get("uploaded_documents", [])
    if uploaded_docs:
        with st.expander("📄 Uploaded Documents (This Session)", expanded=False):
            for i, doc in enumerate(uploaded_docs):
                col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
                with col1:
                    st.text(doc["name"])
                with col2:
                    st.caption(f"{doc['chunks']} chunks")
                with col3:
                    st.caption(f"@{doc['timestamp']}")
                with col4:
                    if st.button(
                        "🗑️", key=f"remove_uploaded_{i}", help="Remove from session"
                    ):
                        st.session_state["uploaded_documents"].pop(i)
                        st.rerun()

    st.divider()

    with st.expander("Manage ingested data", expanded=True):
        col_a, col_b = st.columns([2, 1])
        with col_a:
            if st.button("Refresh list", use_container_width=True):
                st.session_state.pop("ingest_list_cache", None)
                st.rerun()  # Force a rerun to refresh the display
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
                            # Clear all processing flags to allow re-uploading any files
                            keys_to_remove = [
                                key
                                for key in st.session_state
                                if key.startswith("processed_")
                            ]
                            for key in keys_to_remove:
                                st.session_state.pop(key, None)
                            # Clear uploaded documents list
                            st.session_state["uploaded_documents"] = []
                            # Clear file uploader
                            st.session_state["file_uploader_key"] = (
                                st.session_state.get("file_uploader_key", 0) + 1
                            )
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
                            # Clear any processing flags for this file to allow re-upload
                            keys_to_remove = [
                                key
                                for key in st.session_state
                                if key.startswith("processed_") and item.source in key
                            ]
                            for key in keys_to_remove:
                                st.session_state.pop(key, None)
                            # Remove from uploaded documents list if it exists
                            uploaded_docs = st.session_state.get(
                                "uploaded_documents", []
                            )
                            st.session_state["uploaded_documents"] = [
                                doc
                                for doc in uploaded_docs
                                if doc["name"] != item.source
                            ]
            with cols[3]:
                exists = False
                try:
                    # Check if the file exists in uploads directory
                    settings = get_settings()
                    uploads_path = settings.uploads_dir / item.source
                    exists = uploads_path.exists()
                except Exception:
                    exists = False
                st.caption("exists" if exists else "missing")
