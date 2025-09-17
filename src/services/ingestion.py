"""File ingestion service."""

import hashlib
from collections.abc import Iterable
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from src.adapter.ingestor import (
    BaseFileIngestor,
    PdfFileIngestor,
    PlainTextFileIngestor,
)
from src.config.settings import get_settings

__all__ = ["ingest_files", "ingest_texts"]

_ingestors: list[BaseFileIngestor] = [
    PdfFileIngestor(),
    PlainTextFileIngestor(),
]


def _make_id(text: str, source: str, idx: int) -> str:
    """Create a stable unique ID for a chunk based on source, index, and text."""
    digest = hashlib.sha1(f"{source}:{idx}:{text[:48]}".encode()).hexdigest()
    return f"{source}-{idx}-{digest[:10]}"


def _chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Chunk text into overlapping segments of given size and overlap."""
    chunks: list[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + size, n)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)
        if end == n:
            break

        start = end - overlap
        start = max(start, 0)

    return chunks


def _get_ingestor_for(path: Path) -> BaseFileIngestor | None:
    """Get the appropriate ingestor for a given file path based on its extension.

    Args:
        path (Path): The file path to check.

    Returns:
        BaseFileIngestor | None: An instance of the appropriate ingestor, or None if
            unsupported.
    """
    for ingestor in _ingestors:
        if ingestor.can_ingest(path):
            return ingestor
    return None


def ingest_files(paths: Iterable[Path]) -> int:
    """Ingest supported files from disk using registered ingestors.

    Args:
        paths (Iterable[Path]): The file paths to ingest.

    Returns:
        int: Number of chunks stored across all files.
    """
    total = 0
    for path in paths:
        ingestor = _get_ingestor_for(path)
        if ingestor is None:
            continue  # TODO: Do a MIME type check?

        try:
            text = ingestor.load(path)
        except Exception:
            continue

        if text:
            total += ingest_texts([text], source=str(path))

    return total


def ingest_texts(texts: Iterable[str], source: str = "in-memory") -> int:
    """Ingest raw texts with chunking and store in vector DB.

    Args:
        texts (Iterable[str]): The raw text strings to ingest.
        source (str): The source label/filename for metadata.

    Returns:
        int: Number of chunks stored.
    """
    s = get_settings()

    chunks: list[str] = []
    for t in texts:
        chunks.extend(_chunk_text(t, s.chunk_size, s.chunk_overlap))
    if not chunks:
        return 0

    client = chromadb.PersistentClient(path=s.chroma_persist_dir)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=s.embeddings_model, device=s.embeddings_device
    )
    collection = client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embed_fn,
    )

    ids = [_make_id(chunks[i], source, i) for i in range(len(chunks))]
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks, metadatas=metadatas)

    return len(chunks)
