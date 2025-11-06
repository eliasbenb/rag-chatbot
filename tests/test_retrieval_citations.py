# Unit tests for retrieval citation extraction.

# This module injects a tiny `chromadb` stub into sys.modules before importing
# the real retrieval module so tests can run without the real chromadb
# dependency installed.

import sys
import types

# Minimal chromadb stub (only what the module import expects at top-level).
# Inject before importing the project's retrieval module so tests don't need
# the real `chromadb` package installed.
chromadb_mod = types.ModuleType("chromadb")
chromadb_mod.PersistentClient = lambda *args, **kwargs: None

# nested utils.embedding_functions stub
utils_mod = types.ModuleType("chromadb.utils")
embed_mod = types.ModuleType("chromadb.utils.embedding_functions")
embed_mod.SentenceTransformerEmbeddingFunction = lambda *a, **k: None
sys.modules["chromadb"] = chromadb_mod
sys.modules["chromadb.utils"] = utils_mod
sys.modules["chromadb.utils.embedding_functions"] = embed_mod

from src.services.retrieval import RetrievedChunk, extract_citations_from_response


# Superscript citation marks (¹,²,³) map to context chunks in order.
def test_extract_citations_with_superscripts():
    chunks = [
        RetrievedChunk(
            id="1",
            text="First chunk text about apples.",
            score=0.9,
            source="doc1",
        ),
        RetrievedChunk(
            id="2",
            text="Second chunk text about bananas.",
            score=0.8,
            source="doc2",
        ),
    ]

    response = "Apples are good¹. Bananas are yellow²."
    citations = extract_citations_from_response(response, chunks)

    assert len(citations) == 2
    assert citations[0].source == "doc1"
    assert citations[0].citation_number == 1
    assert citations[1].source == "doc2"
    assert citations[1].citation_number == 2


# Quoted substrings are matched against context and returned as citations.
def test_extract_citations_with_quoted_text():
    chunks = [
        RetrievedChunk(
            id="1",
            text='This chunk contains a quoted phrase: "hello world" inside.',
            score=0.5,
            source="docA",
        ),
    ]

    response = 'The model said "hello world" which is notable.'
    citations = extract_citations_from_response(response, chunks)

    assert len(citations) == 1
    assert citations[0].quoted_text == "hello world"
    assert citations[0].source == "docA"


# If no explicit citation markers exist, sentences matching context are cited.
def test_extract_citations_by_sentence_match():
    chunks = [
        RetrievedChunk(
            id="1",
            text=(
                "A long sentence that should match the response. "
                "Another short sentence."
            ),
            score=0.3,
            source="srcX",
        ),
    ]

    response = "Here is a long sentence that should match the response."
    citations = extract_citations_from_response(response, chunks)

    assert len(citations) >= 1
    assert citations[0].source == "srcX"
