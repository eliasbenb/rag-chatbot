"""v1 API router."""

from fastapi import APIRouter

from src.routes.api.v1.chat import router as chat_router
from src.routes.api.v1.evaluation import router as evaluation_router
from src.routes.api.v1.health import router as health_router
from src.routes.api.v1.ingest import router as ingest_router

__all__ = ["router"]

router = APIRouter()

router.include_router(chat_router, prefix="/chat", tags=["chat"])
router.include_router(evaluation_router, prefix="/evaluation", tags=["evaluation"])
router.include_router(health_router, prefix="/health", tags=["health"])
router.include_router(ingest_router, prefix="/ingest", tags=["ingest"])
