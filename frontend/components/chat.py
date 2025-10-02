"""Chat UI component."""

import streamlit as st

from frontend.api.client import ApiClient
from frontend.components.evaluation import render_evaluation_results
from src.routes.api.v1.chat import Citation

__all__ = ["render_chat", "render_citations", "render_context"]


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
                citation_text = (
                    f'**{citation.citation_number}.** "{citation.quoted_text}"'
                )

                source_info = f"({citation.source})"

                st.markdown(citation_text)
                st.caption(source_info)

                st.markdown("")


def _previous_user_prompt(messages: list[dict], idx: int) -> str:
    """Find the most recent user prompt before the given index."""
    for prev_idx in range(idx - 1, -1, -1):
        prev = messages[prev_idx]
        if prev.get("role") == "user":
            return prev.get("content", "")
    return ""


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
    selected_metrics = st.session_state.get("selected_metrics")

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("role") == "assistant":
                if show_context:
                    if msg.get("citations"):
                        render_citations(msg["citations"])
                    if msg.get("context"):
                        render_context(msg["context"])

                evaluation_results = msg.get("evaluation_results")
                if evaluation_results:
                    render_evaluation_results(evaluation_results)

                missing = msg.get("missing_metrics")
                if missing:
                    missing_str = ", ".join(missing)
                    st.caption(f"⚠️ Missing metrics: {missing_str}")

                if st.button("Evaluate response", key=f"eval-btn-{idx}"):
                    prompt = msg.get("prompt") or _previous_user_prompt(
                        st.session_state.messages, idx
                    )
                    if not prompt:
                        st.warning(
                            "Unable to locate the original question for this response."
                        )
                    else:
                        with st.spinner("Evaluating..."):
                            try:
                                evaluation = client.evaluate(
                                    query=prompt,
                                    answer=msg["content"],
                                    context=msg.get("context", []),
                                    citations=msg.get("citations", []),
                                    metrics=selected_metrics or None,
                                )
                            except Exception as exc:  # pragma: no cover - UI feedback
                                st.error(f"Evaluation failed: {exc}")
                            else:
                                st.session_state.messages[idx]["evaluation_results"] = (
                                    evaluation.results
                                )
                                st.session_state.messages[idx]["missing_metrics"] = (
                                    evaluation.missing_metrics
                                )
                                st.rerun()

    # Show chat input only if there are no messages yet,
    # or if the last message is from assistant
    show_input = (
        not st.session_state.messages
        or st.session_state.messages[-1]["role"] == "assistant"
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

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": resp.response,
                    "context": resp.context,
                    "citations": resp.citations,
                    "prompt": prompt,
                }
            )

            st.rerun()
