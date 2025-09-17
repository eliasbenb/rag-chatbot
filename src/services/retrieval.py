"""Context retrieval over vector store."""

from dataclasses import dataclass

import chromadb
from chromadb.utils import embedding_functions

from src.config.settings import get_settings


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with metadata and score."""

    id: str
    text: str
    score: float
    source: str | None


def retrieve(query: str) -> list[RetrievedChunk]:
    """Embed query, search vector DB, and return top chunks.

    Args:
        query (str): The input query string.

    Returns:
        list[RetrievedChunk]: The list of retrieved chunks with metadata.
    """
    s = get_settings()

    client = chromadb.PersistentClient(path=str(s.chroma_persist_dir))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=s.embeddings_model, device=s.embeddings_device
    )
    collection = client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embed_fn,
    )

    res = collection.query(query_texts=[query], n_results=s.top_k)

    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    dists = res.get("distances", [[]])[0]
    metas = res.get("metadatas", [[]])[0]

    out: list[RetrievedChunk] = []
    for i, doc in enumerate(docs):
        meta = metas[i] if i < len(metas) else {}
        out.append(
            RetrievedChunk(
                id=ids[i] if i < len(ids) else str(i),
                text=doc,
                score=float(dists[i]) if i < len(dists) else 0.0,
                source=meta.get("source"),
            )
        )

    return out
