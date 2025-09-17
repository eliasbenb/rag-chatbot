"""WebSocket routes for the API."""

from fastapi import APIRouter

from src.routes.ws.v1 import router as ws_v1_router

router = APIRouter()

router.include_router(ws_v1_router, prefix="/v1", tags=["v1"])
