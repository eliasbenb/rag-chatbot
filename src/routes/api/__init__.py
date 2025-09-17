"""API module for RAG Chatbot."""

from fastapi import APIRouter

from src.routes.api.v1 import router as api_v1_router

__all__ = ["router"]

router = APIRouter()

router.include_router(api_v1_router, prefix="/v1", tags=["v1"])
