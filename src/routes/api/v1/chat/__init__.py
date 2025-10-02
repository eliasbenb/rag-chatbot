"""LLM chat endpoint with RAG integration."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from src.services.chat import chat as chat_service

__all__ = ["ChatRequest", "ChatResponse", "Citation", "RetrievedContext", "router"]


class ChatRequest(BaseModel):
    """Request body for chat endpoint."""

    query: str = Field(..., description="User's question")


class RetrievedContext(BaseModel):
    """Retrieved context item returned alongside the answer."""

    id: str = Field(..., description="ID of the retrieved chunk")
    text: str = Field(..., description="Text of the retrieved chunk")
    score: float = Field(..., description="Relevance score of the chunk")
    source: str | None = Field(None, description="Source/filename of the chunk")


class Citation(BaseModel):
    """A direct citation with quoted text and source information."""

    quoted_text: str = Field(..., description="The exact quoted text from the source")
    source: str = Field(..., description="Source document or filename")
    chunk_id: str = Field(..., description="ID of the source chunk")
    relevance_score: float = Field(
        ..., description="Relevance score of the source chunk"
    )
    citation_number: int = Field(
        ..., description="Number for this citation (1, 2, 3, etc.)"
    )


class ChatResponse(BaseModel):
    """Response body for chat endpoint including the model answer."""

    response: str = Field(..., description="The LLM's answer to the query")
    context: list[RetrievedContext] = Field(
        ..., description="List of retrieved context chunks"
    )
    citations: list[Citation] = Field(
        default_factory=list, description="List of direct citations from the response"
    )


router = APIRouter()


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Chat endpoint that performs retrieval and LLM call.

    Args:
        request (ChatRequest): The chat request body.

    Returns:
        ChatResponse: The chat response including the answer, context, and citations.
    """
    data = chat_service(request.query)

    context: list[RetrievedContext] = [
        RetrievedContext(id=c.id, text=c.text, score=c.score, source=c.source)
        for c in data["context"]
    ]

    citations: list[Citation] = [
        Citation(
            quoted_text=c.quoted_text,
            source=c.source,
            chunk_id=c.chunk_id,
            relevance_score=c.relevance_score,
            citation_number=c.citation_number,
        )
        for c in data.get("citations", [])
    ]

    return ChatResponse(response=data["response"], context=context, citations=citations)
