"""LLM chat endpoint with RAG integration."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from src.services.chat import chat as chat_service

__all__ = ["ChatRequest", "ChatResponse", "router"]


class ChatRequest(BaseModel):
    """Request body for chat endpoint."""

    query: str = Field(..., description="User's question")


class RetrievedContext(BaseModel):
    """Retrieved context item returned alongside the answer."""

    id: str = Field(..., description="ID of the retrieved chunk")
    text: str = Field(..., description="Text of the retrieved chunk")
    score: float = Field(..., description="Relevance score of the chunk")
    source: str | None = Field(None, description="Source/filename of the chunk")


class ChatResponse(BaseModel):
    """Response body for chat endpoint including the model answer."""

    response: str = Field(..., description="The LLM's answer to the query")
    context: list[RetrievedContext] = Field(
        ..., description="List of retrieved context chunks"
    )


router = APIRouter()


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Chat endpoint that performs retrieval and LLM call.

    Args:
        request (ChatRequest): The chat request body.

    Returns:
        ChatResponse: The chat response including the answer and context.
    """
    data = chat_service(request.query)

    context: list[RetrievedContext] = [
        RetrievedContext(id=c.id, text=c.text, score=c.score, source=c.source)
        for c in data["context"]
    ]

    return ChatResponse(response=data["response"], context=context)
