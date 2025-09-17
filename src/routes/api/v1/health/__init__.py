"""Health check route."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

__all__ = ["HealthResponse", "router"]


class HealthResponse(BaseModel):
    """Response body for health check endpoint."""

    status: str = Field(..., description="Health status")


router = APIRouter()


@router.get("", response_model=HealthResponse)
def health() -> HealthResponse:
    """Basic health check.

    Returns:
        HealthResponse: {"status": "ok"}
    """
    return HealthResponse(status="ok")
