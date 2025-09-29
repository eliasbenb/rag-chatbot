"""Chat UI component."""

import streamlit as st

from frontend.api.client import ApiClient
from src.routes.api.v1.chat import Citation

__all__ = ["render_chat", "render_context", "render_citations"]


def render_context(ctx: list) -> None:
    """Render retrieved context chunks in an expander."""
    if not ctx:
        return

    with st.expander("Retrieved context", expanded=False):
        for i, c in enumerate(ctx, start=1):
            score = f" (score: {c.score:.3f})" if hasattr(c, "score") else ""
            src = f" — {c.source}" if getattr(c, "source", None) else ""
            st.markdown(f"**{i}.** {c.text}{src}{score}")


def render_citations(citations: list[Citation]) -> None:
    """Render structured citations with numbered references and source information."""
    if not citations:
        return

    with st.expander("📚 Sources", expanded=True):
        st.markdown("**References:**")
        
        for citation in citations:
            with st.container():
                # Create a clean citation format
                citation_text = f'**{citation.citation_number}.** "{citation.quoted_text}"'
                
                source_info = f"({citation.source})"
                
                st.markdown(citation_text)
                st.caption(source_info)
                
                st.markdown("")


def render_chat(client: ApiClient, show_context: bool) -> None:
    """Render the main chat interface.

    Args:
        client (ApiClient): The API client to use for chat requests.
        show_context (bool): Whether to show retrieved context with answers.
    """
    st.subheader("Chat")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display all messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if show_context and msg.get("role") == "assistant":
                if msg.get("citations"):
                    render_citations(msg["citations"])
                if msg.get("context"):
                    render_context(msg["context"])

    # Show chat input only if there are no messages yet, or if the last message is from assistant
    show_input = (
        not st.session_state.messages or 
        st.session_state.messages[-1]["role"] == "assistant"
    )
    
    if show_input:
        st.markdown("---")
        prompt = st.chat_input("Ask a question about your data...")
        
        if prompt:
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Handle the API call with spinner
            with st.spinner("Thinking..."):
                try:
                    resp = client.chat(prompt)
                except Exception as e:
                    st.error(f"Chat request failed: {e}")
                    return
            
            # Add assistant response to chat history
            with st.chat_message("assistant"):
                st.markdown(resp.response)
                if show_context:
                    if resp.citations:
                        render_citations(resp.citations)
                    render_context(resp.context)
            
            st.session_state.messages.append(
                {
                    "role": "assistant", 
                    "content": resp.response, 
                    "context": resp.context,
                    "citations": resp.citations
                }
            )
