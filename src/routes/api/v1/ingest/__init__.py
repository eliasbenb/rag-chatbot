"""Ingestion endpoints."""

from pathlib import Path

from fastapi import APIRouter, File, UploadFile
from pydantic import BaseModel, Field

from src.config.settings import get_settings
from src.services.ingestion import (
    delete_all,
    delete_by_source,
    ingest_files,
    ingest_texts,
    list_sources,
)

__all__ = [
    "IngestDeleteResponse",
    "IngestListItem",
    "IngestListResponse",
    "IngestResponse",
    "router",
]


class IngestResponse(BaseModel):
    """Response body for ingestion endpoints."""

    chunks_added: int = Field(
        ..., description="Number of chunks added to the vector store"
    )


class IngestListItem(BaseModel):
    """A single source and its count."""

    source: str = Field(..., description="Source label, typically a filename")
    count: int = Field(..., description="Number of chunks for this source")
    uri: str | None = Field(
        None,
        description=(
            "URI pointing to the uploaded file if available (served under /uploads)."
        ),
    )


class IngestListResponse(BaseModel):
    """List of sources currently present in the vector store."""

    items: list[IngestListItem]


class IngestDeleteResponse(BaseModel):
    """Delete operation result."""

    deleted: int = Field(..., description="Number of chunks deleted")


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
    s = get_settings()
    s.uploads_dir.mkdir(parents=True, exist_ok=True)
    original_name = Path(file.filename or "upload").name

    # Increment filename if it already exists to avoid overwriting
    target = s.uploads_dir / original_name
    i = 1
    while target.exists():
        stem = Path(original_name).stem
        suffix = Path(original_name).suffix
        target = s.uploads_dir / f"{stem} ({i}){suffix}"
        i += 1

    content = await file.read()
    target.write_bytes(content)

    # Use the original filename as the source name (not the incremented filename)
    count = ingest_files([target], source_name=original_name)

    return IngestResponse(chunks_added=count)


@router.get("/list", response_model=IngestListResponse)
def list_ingests_endpoint() -> IngestListResponse:
    """List all distinct sources present in the vector store."""
    settings = get_settings()
    base = "/uploads"
    items: list[IngestListItem] = []

    for s in list_sources():
        uri = None
        try:
            src_path = Path(s.source)
            if src_path.is_absolute() and settings.uploads_dir in src_path.parents:
                rel = src_path.relative_to(settings.uploads_dir)
                uri = f"{base}/{rel.as_posix()}"
            elif not src_path.is_absolute():
                candidate = settings.uploads_dir / src_path
                if candidate.exists():
                    uri = f"{base}/{src_path.as_posix()}"
        except Exception:
            uri = None
        items.append(IngestListItem(source=s.source, count=s.count, uri=uri))

    return IngestListResponse(items=items)


@router.delete("/by-source", response_model=IngestDeleteResponse)
def delete_by_source_endpoint(source: str) -> IngestDeleteResponse:
    """Delete all chunks that have the given `source` metadata.

    Args:
        source (str): The source metadata to delete.

    Returns:
        IngestDeleteResponse: The result of the delete operation.
    """
    deleted = delete_by_source(source)
    return IngestDeleteResponse(deleted=deleted)


@router.delete("/all", response_model=IngestDeleteResponse)
def delete_all_endpoint() -> IngestDeleteResponse:
    """Delete all chunks from the vector store.

    Returns:
        IngestDeleteResponse: The result of the delete operation.
    """
    deleted = delete_all()
    return IngestDeleteResponse(deleted=deleted)
