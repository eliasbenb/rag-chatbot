"""Route definitions for the API and web app."""

from fastapi import APIRouter

from src.routes.api import router as api_router
from src.routes.ws import router as ws_router

__all__ = ["router"]

router = APIRouter()

router.include_router(api_router, prefix="/api", tags=["api"])
router.include_router(ws_router, prefix="/ws", tags=["ws"])
