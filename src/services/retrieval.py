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


@dataclass
class Citation:
    """A direct citation with quoted text and source information."""

    quoted_text: str
    source: str
    chunk_id: str
    relevance_score: float
    citation_number: int = 1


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


def extract_citations_from_response(
    response: str, context_chunks: list[RetrievedChunk]
) -> list[Citation]:
    """Extract numbered citations from the LLM response and match them to context chunks.

    Args:
        response: The LLM response text
        context_chunks: The retrieved context chunks used to generate the response

    Returns:
        List of citations with quoted text and source information
    """
    import re

    citations = []

    citation_pattern = r"[¹²³⁴⁵⁶⁷⁸⁹]"
    citation_numbers = re.findall(citation_pattern, response)

    if citation_numbers:
        for i, citation_mark in enumerate(citation_numbers, 1):
            if i <= len(context_chunks):
                chunk = context_chunks[i - 1]

                best_sentence = ""
                if chunk.text:
                    sentences = chunk.text.split(". ")
                    for sentence in sentences:
                        if len(sentence) > 20:
                            best_sentence = sentence.strip()
                            break

                    if not best_sentence:
                        best_sentence = chunk.text.strip()

                citation = Citation(
                    quoted_text=best_sentence,
                    source=chunk.source or "Unknown",
                    chunk_id=chunk.id,
                    relevance_score=chunk.score,
                    citation_number=i,
                )
                citations.append(citation)
    else:
        quote_pattern = r'"([^"]+)"'
        quoted_matches = re.findall(quote_pattern, response)

        if quoted_matches:
            for i, quoted_text in enumerate(quoted_matches, 1):
                best_match = None
                best_score = 0.0

                for chunk in context_chunks:
                    if chunk.text and quoted_text.lower() in chunk.text.lower():
                        similarity = (
                            len(quoted_text) / len(chunk.text) if chunk.text else 0
                        )
                        if similarity > best_score:
                            best_score = similarity
                            best_match = chunk

                if best_match and best_score > 0.1:
                    citation = Citation(
                        quoted_text=quoted_text,
                        source=best_match.source or "Unknown",
                        chunk_id=best_match.id,
                        relevance_score=best_match.score,
                        citation_number=i,
                    )
                    citations.append(citation)
        else:
            for i, chunk in enumerate(context_chunks, 1):
                if chunk.text:
                    chunk_sentences = chunk.text.split(". ")
                    for sentence in chunk_sentences:
                        if len(sentence) > 20 and sentence.lower() in response.lower():
                            # Found a match - treat as citation
                            citation = Citation(
                                quoted_text=sentence.strip(),
                                source=chunk.source or "Unknown",
                                chunk_id=chunk.id,
                                relevance_score=chunk.score,
                                citation_number=i,
                            )
                            citations.append(citation)
                            break  # Only add one citation per chunk

    return citations
