# Unit tests for retrieval citation extraction helpers.

from src.services.retrieval import RetrievedChunk, extract_citations_from_response


def make_chunk(
    id: str, text: str, score: float = 0.9, source: str | None = "src"
) -> RetrievedChunk:
    # Create a small RetrievedChunk instance for tests.
    return RetrievedChunk(id=id, text=text, score=score, source=source)


# Superscript citation markers are mapped to chunks in order.
def test_extract_superscript_citations_ordered():
    response = "The model says something important\u00b9 and also another fact\u00b2."
    chunks = [
        make_chunk(
            "c1",
            "This is the first chunk with a long sentence that qualifies.",
        ),
        make_chunk(
            "c2",
            "Second chunk contains another qualifying sentence that is long enough.",
        ),
    ]

    citations = extract_citations_from_response(response, chunks)

    assert len(citations) == 2
    assert citations[0].chunk_id == "c1"
    assert citations[1].chunk_id == "c2"
    assert citations[0].citation_number == 1
    assert citations[1].citation_number == 2


# Quoted text in the response should match the best chunk containing it.
def test_extract_quoted_text_matches_chunk():
    response = 'The assistant wrote "another qualifying sentence that is long enough."'
    chunks = [
        make_chunk("c1", "Short chunk."),
        make_chunk(
            "c2",
            "This chunk contains another qualifying sentence that is long enough.",
        ),
    ]

    citations = extract_citations_from_response(response, chunks)

    assert len(citations) == 1
    assert citations[0].chunk_id == "c2"
    assert "another qualifying sentence" in citations[0].quoted_text


# If a chunk sentence appears verbatim in the response it should be cited.
def test_extract_sentence_contained_in_response():
    chunks = [
        make_chunk("c1", "An unrelated short chunk."),
        make_chunk(
            "c2",
            "A very specific sentence that appears verbatim in the response and "
            "is long enough.",
        ),
    ]
    response = (
        "Answer: A very specific sentence that appears verbatim in the response "
        "and is long enough."
    )

    citations = extract_citations_from_response(response, chunks)

    assert len(citations) == 1
    assert citations[0].chunk_id == "c2"
    assert citations[0].source == "src"
