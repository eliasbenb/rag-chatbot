"""Entry point for rag-chatbot server."""

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src import __version__
from src.config.settings import get_settings
from src.routes import router
from src.routes.api.v1.chat import router as chat_router
from src.routes.api.v1.ingest import router as ingest_router

settings = get_settings()

app = FastAPI(
    title="RAG Chatbot",
    description=(
        "A Retrieval-Augmented Generation Chatbot for CS 1980 capstone project "
        "at the University of Pittsburgh."
    ),
    version=__version__,
)

# Mount the ingestion endpoints under /api/v1/ingest
app.include_router(ingest_router, prefix="/api/v1/ingest")
# Mount the ingestion endpoints under /api/v1/chat
app.include_router(chat_router, prefix="/api/v1/chat")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)

try:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    app.mount(
        "/uploads",
        StaticFiles(directory=str(settings.uploads_dir), html=False),
        name="uploads",
    )
except Exception:
    pass

if __name__ == "__main__":
    uvicorn.run(app, host=settings.web_host, port=settings.web_port)
