"""Ingestion endpoints."""

from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, File, UploadFile
from pydantic import BaseModel, Field

from src.services.ingestion import ingest_files, ingest_texts

__all__ = ["IngestResponse", "router"]


class IngestResponse(BaseModel):
    """Response body for ingestion endpoints."""

    chunks_added: int = Field(
        ..., description="Number of chunks added to the vector store"
    )


router = APIRouter()


@router.post("/text", response_model=IngestResponse)
def ingest_text_endpoint(text: str) -> IngestResponse:
    """Ingest plain text.

    Args:
        text (str): The text to ingest.

    Returns:
        IngestResponse: Number of chunks added.
    """
    count = ingest_texts([text], source="api:text")
    return IngestResponse(chunks_added=count)


@router.post("/file", response_model=IngestResponse)
async def ingest_file_endpoint(file: UploadFile = File(...)) -> IngestResponse:
    """Ingest an uploaded file.

    Args:
        file (UploadFile): The uploaded file.

    Returns:
        IngestResponse: Number of chunks added.
    """
    suffix = Path(file.filename or "unknown_rag_ingest_upload").suffix
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        count = ingest_files([tmp_path])
    finally:
        with suppress(Exception):
            tmp_path.unlink(missing_ok=True)

    return IngestResponse(chunks_added=count)
