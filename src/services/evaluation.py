"""LLM-driven evaluation service with pluggable metrics."""

from collections.abc import Iterable

from openai import OpenAI

import src.adapter.evaluation.metrics  # noqa: F401  # ensure metric registration
from src.adapter.evaluation.base import (
    EvaluationMetricInfo,
    EvaluationMetricResult,
    EvaluationPayload,
    get_metric_instances,
    list_metric_info,
)
from src.config.settings import get_settings

__all__ = ["evaluate", "list_metrics"]


def evaluate(
    payload: EvaluationPayload,
    metric_keys: Iterable[str] | None = None,
) -> list[EvaluationMetricResult]:
    """Evaluate a chat response against the requested metrics.

    Args:
        payload (EvaluationPayload): The evaluation payload including query, answer,
            context, and citations.
        metric_keys (Iterable[str] | None): Optional list of metric keys to evaluate.

    Returns:
        list[EvaluationMetricResult]: List of evaluation results for each metric.
    """
    s = get_settings()

    api_key = s.openai_api_key.get_secret_value() if s.openai_api_key else "sk-no-key"
    client = OpenAI(api_key=api_key, base_url=s.openai_base_url)

    metrics = get_metric_instances(metric_keys)
    if not metrics:
        return []

    results: list[EvaluationMetricResult] = []
    for metric in metrics:
        messages = metric.build_messages(payload)
        completion = client.chat.completions.create(
            messages=messages,
            model=s.evaluate_model,
            temperature=0.0,
        )

        content = ""
        try:
            content = completion.choices[0].message.content or ""
        except (AttributeError, IndexError):
            content = ""

        result = metric.parse_response(payload, content)
        results.append(result)

    return results


def list_metrics(
    metric_keys: Iterable[str] | None = None,
) -> list[EvaluationMetricInfo]:
    """Return available metric metadata for discovery and UI.

    Args:
        metric_keys (Iterable[str] | None): Optional list of metric keys to include.

    Returns:
        list[EvaluationMetricInfo]: List of metric metadata objects.
    """
    return list_metric_info(metric_keys)
