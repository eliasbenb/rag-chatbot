"""Reusable render helpers for evaluation results."""

from __future__ import annotations

import streamlit as st

from src.routes.api.v1.evaluation import EvaluationMetricResult

__all__ = ["render_evaluation_results"]


def _score_to_percent(score: float) -> int:
    percentage = max(0.0, min(1.0, score)) * 100
    return max(0, min(100, int(percentage + 0.5)))


def render_evaluation_results(results: list[EvaluationMetricResult]) -> None:
    """Render evaluation results in expandable panels."""
    if not results:
        return

    st.markdown("### 📊 Evaluation")
    for result in results:
        score_percent = _score_to_percent(result.score)
        header = f"{result.name} — {result.rating.title()} ({score_percent}%)"
        with st.expander(header, expanded=False):
            st.progress(result.score)
            st.markdown(f"**Score:** {result.score:.2f}")
            st.markdown(f"**Confidence:** {result.confidence.title()}")
            st.markdown(f"**Explanation:** {result.explanation}")
            with st.expander("Rubric", expanded=False):
                st.caption(result.rubric)
            if result.raw_response:
                with st.expander("Raw LLM output", expanded=False):
                    st.code(result.raw_response, language="json")
