"""File ingestion and management service."""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from src.adapter.chunker import (
    BaseChunker,
    FixedLengthChunker,
    LLMChunker,
    SemanticChunker,
    RecursiveCharacterChunker
)
from src.adapter.ingestor import (
    BaseFileIngestor,
    DocxFileIngestor,
    HtmlFileIngestor,
    PdfFileIngestor,
    PlainTextFileIngestor,
)
from src.config.settings import ChunkerStrategy, Settings, get_settings

__all__ = [
    "delete_all",
    "delete_by_source",
    "ingest_files",
    "ingest_texts",
    "list_sources",
]

_ingestors: list[BaseFileIngestor] = [
    PdfFileIngestor(),
    PlainTextFileIngestor(),
    DocxFileIngestor(),
    HtmlFileIngestor(),
]


@dataclass
class IngestSource:
    """Represents a unique source label and the number of chunks for it."""

    source: str
    count: int


def _make_id(text: str, source: str, idx: int) -> str:
    """Create a stable unique ID for a chunk based on source, index, and text."""
    digest = hashlib.sha1(f"{source}:{idx}:{text[:48]}".encode()).hexdigest()
    return f"{source}-{idx}-{digest[:10]}"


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


def ingest_files(paths: Iterable[Path], source_name: str | None = None) -> int:
    """Ingest supported files from disk using registered ingestors.

    Args:
        paths (Iterable[Path]): The file paths to ingest.
        source_name (str | None): Override source name for all files.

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
            source = source_name if source_name else str(path)
            total += ingest_texts([text], source=source)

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
    chunker = _build_chunker(s)

    chunks: list[str] = []
    for t in texts:
        chunks.extend(chunker.chunk(t))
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


def _get_collection():
    """Get the Chroma collection with configured embedding function."""
    s = get_settings()
    client = chromadb.PersistentClient(path=s.chroma_persist_dir)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=s.embeddings_model, device=s.embeddings_device
    )
    return client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embed_fn,
    )


def _build_chunker(settings: Settings) -> BaseChunker:
    """Return an instantiated chunker based on current settings."""
    strategy = settings.chunker_strategy
    size = settings.chunk_size
    overlap = settings.chunk_overlap

    if strategy == ChunkerStrategy.FIXED:
        return FixedLengthChunker(size=size, overlap=overlap)

    if strategy == ChunkerStrategy.LLM:
        api_key = (
            settings.openai_api_key.get_secret_value()
            if settings.openai_api_key
            else None
        )
        return LLMChunker(
            model=settings.chat_model,
            api_key=api_key,
            base_url=settings.openai_base_url,
            target_size=size,
            overlap=overlap,
        )

    if strategy == ChunkerStrategy.SEMANTIC:
        return SemanticChunker(
            size=size,
            overlap=overlap,
            similarity_threshold=settings.semantic_similarity_threshold,
            min_chunk_size=settings.min_chunk_size,
        )
    if strategy == ChunkerStrategy.RECURSIVE:
        return RecursiveCharacterChunker(
            chunk_size=size,
            chunk_overlap=overlap,
        )

    raise ValueError(f"Unsupported chunker strategy: {strategy}")


def list_sources() -> list[IngestSource]:
    """Return distinct metadata sources with their chunk counts.

    Note: This scans the collection metadatas; for large corpora consider a
    cached index.
    """
    collection = _get_collection()
    # ids are always included by default; include metadatas explicitly
    data = collection.get(include=["metadatas"], where=None)
    metadatas = data.get("metadatas", []) or []
    sources: dict[str, int] = {}
    for meta in metadatas:
        if not isinstance(meta, dict):
            continue
        src = meta.get("source")
        if not src:
            continue
        sources[src] = sources.get(src, 0) + 1
    return [IngestSource(source=k, count=v) for k, v in sorted(sources.items())]


def delete_by_source(source: str) -> int:
    """Delete all chunks whose metadata.source matches the provided value.

    Returns the number of deleted chunks.
    """
    if not source:
        return 0
    collection = _get_collection()
    # Find matching IDs to compute a precise deleted count
    data = collection.get(where={"source": source})
    ids = data.get("ids", []) or []
    flat_ids: list[str] = []
    # Chroma may return [[...]] or [...] depending on version; normalize
    if ids and isinstance(ids[0], list):
        for sub in ids:
            flat_ids.extend(sub)
    else:
        flat_ids = list(ids)
    if flat_ids:
        collection.delete(ids=flat_ids)
    return len(flat_ids)


def delete_all() -> int:
    """Delete all chunks from the collection and return how many were removed."""
    collection = _get_collection()
    data = collection.get(where=None)
    ids = data.get("ids", []) or []
    flat_ids: list[str] = []
    if ids and isinstance(ids[0], list):
        for sub in ids:
            flat_ids.extend(sub)
    else:
        flat_ids = list(ids)
    if flat_ids:
        collection.delete(ids=flat_ids)
    return len(flat_ids)
