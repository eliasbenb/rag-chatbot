"""Evaluation endpoints that wrap LLM-judged metrics."""

from dataclasses import asdict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.adapter.evaluation.base import (
    EvaluationCitation,
    EvaluationContextChunk,
    EvaluationPayload,
)
from src.routes.api.v1.chat import Citation, RetrievedContext
from src.services.evaluation import evaluate, list_metrics

__all__ = [
    "EvaluationMetricInfo",
    "EvaluationMetricResult",
    "EvaluationRequest",
    "EvaluationResponse",
    "router",
]


class EvaluationMetricInfo(BaseModel):
    """Metadata describing an evaluation metric."""

    key: str = Field(..., description="Unique identifier for the metric")
    name: str = Field(..., description="Human-friendly metric name")
    description: str = Field(..., description="Short summary of what is measured")
    rubric: str = Field(..., description="Detailed rubric used by the metric")


class EvaluationMetricResult(BaseModel):
    """A single metric result including score and qualitative feedback."""

    key: str = Field(..., description="Metric identifier")
    name: str = Field(..., description="Metric display name")
    description: str = Field(..., description="Metric description")
    score: float = Field(..., ge=0.0, le=1.0, description="Score between 0 and 1")
    rating: str = Field(..., description="Bucketed qualitative rating")
    explanation: str = Field(..., description="Natural-language justification")
    confidence: str = Field(..., description="Evaluator confidence level")
    rubric: str = Field(..., description="Rubric excerpt used for scoring")
    raw_response: str | None = Field(
        default=None,
        description="Raw JSON string returned by the LLM judge (for debugging)",
    )


class EvaluationRequest(BaseModel):
    """Request body for running one or more evaluation metrics."""

    query: str = Field(..., description="Original user question")
    answer: str = Field(..., description="Assistant answer to evaluate")
    context: list[RetrievedContext] = Field(
        default_factory=list,
        description="Context chunks that were provided to the assistant",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Citations emitted by the assistant answer",
    )
    metrics: list[str] | None = Field(
        default=None,
        description="Optional subset of metric keys to evaluate; defaults to all",
    )


class EvaluationResponse(BaseModel):
    """Response body holding metric results."""

    metrics: list[str] = Field(..., description="Ordered list of metrics that ran")
    results: list[EvaluationMetricResult] = Field(
        ..., description="Detailed evaluation results per metric"
    )
    missing_metrics: list[str] = Field(
        default_factory=list,
        description="Requested metric keys that were not found/ran",
    )


router = APIRouter()


@router.get("/metrics", response_model=list[EvaluationMetricInfo])
def get_metrics() -> list[EvaluationMetricInfo]:
    """List available evaluation metrics for discovery.

    Returns:
        list[EvaluationMetricInfo]: List of available evaluation metrics.
    """
    return [
        EvaluationMetricInfo.model_validate(asdict(info)) for info in list_metrics()
    ]


@router.post("", response_model=EvaluationResponse)
def run_evaluation(request: EvaluationRequest) -> EvaluationResponse:
    """Run LLM-based evaluation across one or more metrics.

    Args:
        request (EvaluationRequest): The evaluation request including chat components.

    Returns:
        EvaluationResponse: The evaluation results including any missing metrics.
    """
    payload = EvaluationPayload(
        query=request.query,
        answer=request.answer,
        context=[
            EvaluationContextChunk(
                id=item.id,
                text=item.text,
                source=item.source,
                score=item.score,
            )
            for item in request.context
        ],
        citations=[
            EvaluationCitation(
                quoted_text=citation.quoted_text,
                source=citation.source,
                chunk_id=citation.chunk_id,
                relevance_score=citation.relevance_score,
                citation_number=citation.citation_number,
            )
            for citation in request.citations
        ],
    )

    results = evaluate(payload, metric_keys=request.metrics)

    if request.metrics and not results:
        raise HTTPException(
            status_code=400,
            detail="None of the requested metrics were found.",
        )

    missing: list[str] = []
    if request.metrics:
        resolved = {result.key.lower() for result in results}
        missing = sorted(key for key in request.metrics if key.lower() not in resolved)

    output_results = [
        EvaluationMetricResult.model_validate(asdict(result)) for result in results
    ]

    return EvaluationResponse(
        metrics=[result.key for result in results],
        results=output_results,
        missing_metrics=missing,
    )
