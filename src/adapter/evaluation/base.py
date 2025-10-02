"""Base classes and helpers for LLM-based evaluation metrics."""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from textwrap import dedent
from typing import ClassVar

__all__ = [
    "BaseEvaluationMetric",
    "EvaluationCitation",
    "EvaluationContextChunk",
    "EvaluationMetricInfo",
    "EvaluationMetricResult",
    "EvaluationPayload",
    "get_metric_classes",
    "get_metric_instances",
    "list_metric_info",
]


@dataclass(slots=True)
class EvaluationContextChunk:
    """Represents a retrieved chunk that informed the assistant answer."""

    id: str
    text: str
    source: str | None = None
    score: float | None = None


@dataclass(slots=True)
class EvaluationCitation:
    """Represents a citation emitted by the assistant response."""

    quoted_text: str
    source: str
    chunk_id: str | None = None
    relevance_score: float | None = None
    citation_number: int | None = None


@dataclass(slots=True)
class EvaluationPayload:
    """Input payload delivered to evaluation metrics."""

    query: str
    answer: str
    context: list[EvaluationContextChunk]
    citations: list[EvaluationCitation]


@dataclass(slots=True)
class EvaluationMetricInfo:
    """Metadata describing an evaluation metric."""

    key: str
    name: str
    description: str
    rubric: str


@dataclass(slots=True)
class EvaluationMetricResult:
    """Structured result returned by an evaluation metric."""

    key: str
    name: str
    description: str
    score: float
    rating: str
    explanation: str
    confidence: str
    rubric: str
    raw_response: str | None = None


class BaseEvaluationMetric:
    """Abstract base class for LLM-judged evaluation metrics."""

    key: ClassVar[str | None] = None
    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    rubric: ClassVar[str] = ""
    rating_options: ClassVar[tuple[str, ...]] = ("poor", "fair", "good", "excellent")
    confidence_options: ClassVar[tuple[str, ...]] = ("low", "medium", "high")
    json_schema_hint: ClassVar[str] = dedent(
        """
        Return a strict JSON object with the following keys:
        - "score": float between 0 and 1 inclusive.
        - "rating": string label describing performance. Choose from {ratings}.
        - "explanation": brief natural-language justification of the score.
        - "confidence": evaluator certainty. Choose from {confidence}.
        - "evidence": optional list of short bullet strings citing relevant context.
        No additional commentary is allowed outside the JSON object.
        """
    ).strip()

    def __init_subclass__(cls, **kwargs):
        """Register concrete subclasses by their metric key."""
        super().__init_subclass__(**kwargs)
        key = getattr(cls, "key", None)
        if key:
            if key in _metric_registry and _metric_registry[key] is not cls:
                raise ValueError(f"Duplicate evaluation metric key registered: {key}")
            _metric_registry[key] = cls

    def build_messages(self, payload: EvaluationPayload) -> list[dict[str, str]]:
        """Construct chat messages to send to the LLM for this metric.

        Args:
            payload (EvaluationPayload): The evaluation payload including query, answer,
                context, and citations.

        Returns:
            list[dict[str, str]]: List of chat messages with 'role' and 'content' keys.
        """
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(payload)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def parse_response(
        self, payload: EvaluationPayload, raw_response: str
    ) -> EvaluationMetricResult:
        """Parse the LLM response into a structured metric result.

        Args:
            payload (EvaluationPayload): The original evaluation payload.
            raw_response (str): The raw text response from the LLM.

        Returns:
            EvaluationMetricResult: The parsed evaluation result.
        """
        data = self._extract_json(raw_response)
        if not isinstance(data, dict):
            return self._error_result(
                f"Unable to parse JSON response for metric '{self.key}'.", raw_response
            )

        score = self._normalize_score(data.get("score"))
        rating = self._normalize_rating(data.get("rating"))
        explanation = self._normalize_text(data.get("explanation"))
        confidence = self._normalize_confidence(data.get("confidence"))

        if not explanation:
            explanation = "No explanation provided."

        return EvaluationMetricResult(
            key=self.key or "unknown",
            name=self.name,
            description=self.description,
            score=score,
            rating=rating,
            explanation=explanation,
            confidence=confidence,
            rubric=self.rubric,
            raw_response=raw_response.strip() or None,
        )

    def _build_system_prompt(self) -> str:
        """Construct the shared system prompt for evaluation metrics."""
        ratings = ", ".join(self.rating_options)
        confidences = ", ".join(self.confidence_options)
        schema = self.json_schema_hint.format(ratings=ratings, confidence=confidences)
        return dedent(
            f"""
            You are an impartial evaluator of retrieval-augmented chatbot answers.
            Focus exclusively on the metric '{self.name}'. {self.description}
            Use the provided rubric to decide a score.
            {schema}
            """
        ).strip()

    def _build_user_prompt(self, payload: EvaluationPayload) -> str:
        """Construct the user prompt including the evaluation payload."""
        context_block = self._format_context(payload.context)
        citation_block = self._format_citations(payload.citations)
        return dedent(
            f"""
            <metric>
            {self.rubric.strip()}
            </metric>

            <query>
            {payload.query.strip()}
            </query>

            <answer>
            {payload.answer.strip()}
            </answer>

            <context>
            {context_block}
            </context>

            <citations>
            {citation_block}
            </citations>
            """
        ).strip()

    def _format_context(self, context: Iterable[EvaluationContextChunk]) -> str:
        """Format context chunks into a readable block."""
        lines: list[str] = []
        for idx, chunk in enumerate(context, start=1):
            score_part = f" score={chunk.score:.3f}" if chunk.score is not None else ""
            source_part = f" source={chunk.source}" if chunk.source else ""
            lines.append(
                dedent(
                    f"""
                    [{idx}]{source_part}{score_part}
                    {chunk.text.strip()}
                    """
                ).strip()
            )

        if not lines:
            return "<none>"

        return "\n\n".join(lines)

    def _format_citations(self, citations: Iterable[EvaluationCitation]) -> str:
        """Format citations into a readable block."""
        lines: list[str] = []
        for citation in citations:
            number_part = (
                f"#{citation.citation_number}"
                if citation.citation_number is not None
                else ""
            )
            score_part = (
                f" score={citation.relevance_score:.3f}"
                if citation.relevance_score is not None
                else ""
            )
            lines.append(
                dedent(
                    f"""
                    {number_part} source={citation.source}{score_part}
                    quote="{citation.quoted_text.strip()}"
                    """
                ).strip()
            )

        if not lines:
            return "<none>"

        return "\n\n".join(lines)

    def _extract_json(self, text: str) -> dict | None:
        """Extract a JSON object from the given text."""
        text = (text or "").strip()
        if not text:
            return None

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None

        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    def _normalize_score(self, score: object) -> float:
        """Normalize the score to a float between 0 and 1 inclusive."""
        try:
            value = float(score)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, value))

    def _normalize_rating(self, rating: object) -> str:
        """Normalize the rating to one of the allowed options, or 'unknown'."""
        if isinstance(rating, str):
            lower = rating.strip().lower()
            for option in self.rating_options:
                if lower == option:
                    return option
        return "unknown"

    def _normalize_confidence(self, confidence: object) -> str:
        """Normalize the confidence to one of the allowed options, or 'unknown'."""
        if isinstance(confidence, str):
            lower = confidence.strip().lower()
            for option in self.confidence_options:
                if lower == option:
                    return option
        return "unknown"

    def _normalize_text(self, explanation: object) -> str:
        """Clean up explanation text."""
        if isinstance(explanation, str):
            return explanation.strip()
        return ""

    def _error_result(self, message: str, raw_response: str) -> EvaluationMetricResult:
        """Generate a standardized error result for this metric."""
        return EvaluationMetricResult(
            key=self.key or "unknown",
            name=self.name,
            description=self.description,
            score=0.0,
            rating="error",
            explanation=message,
            confidence="unknown",
            rubric=self.rubric,
            raw_response=raw_response.strip() or None,
        )


_metric_registry: dict[str, type[BaseEvaluationMetric]] = {}


def get_metric_classes() -> dict[str, type[BaseEvaluationMetric]]:
    """Return a copy of the registered metric classes keyed by metric id.

    Returns:
        dict[str, type[BaseEvaluationMetric]]: Mapping of metric keys to classes.
    """
    return dict(_metric_registry)


def get_metric_instances(
    keys: Iterable[str] | None = None,
) -> list[BaseEvaluationMetric]:
    """Instantiate registered metrics, optionally filtering by keys.

    Args:
        keys (Iterable[str] | None): Optional list of metric keys to instantiate.

    Returns:
        list[BaseEvaluationMetric]: List of instantiated metric objects.
    """
    instances: list[BaseEvaluationMetric] = []
    if keys is None:
        for metric_cls in _metric_registry.values():
            instances.append(metric_cls())
        return instances

    for key in keys:
        metric_cls = _metric_registry.get(key)
        if metric_cls is not None:
            instances.append(metric_cls())
    return instances


def list_metric_info(keys: Iterable[str] | None = None) -> list[EvaluationMetricInfo]:
    """Return metadata for the requested metrics.

    Args:
        keys (Iterable[str] | None): Optional list of metric keys to include.

    Returns:
        list[EvaluationMetricInfo]: List of metric metadata objects.
    """
    infos: list[EvaluationMetricInfo] = []
    for metric in get_metric_instances(keys):
        infos.append(
            EvaluationMetricInfo(
                key=metric.key or "unknown",
                name=metric.name,
                description=metric.description,
                rubric=metric.rubric,
            )
        )
    return infos
