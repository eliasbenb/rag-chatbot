# Unit test for superscript citation detection.

# Targets `retrieval.extract_citations_from_response` and verifies the
# regex pattern that matches superscript digits (¹, ², ³, ...) and ensures
# they map to the corresponding retrieved chunks in order.

from src.services.retrieval import RetrievedChunk, extract_citations_from_response


def make_chunk(
    id: str, text: str, score: float = 1.0, source: str | None = "src"
) -> RetrievedChunk:
    # Create a RetrievedChunk for tests.
    return RetrievedChunk(id=id, text=text, score=score, source=source)


# Superscript marks in the response should map 1-to-1 to chunks (e.g. A¹ → first chunk).
def test_superscript_pattern_maps_to_chunks():
    response = "Fact A\u00b9 and Fact B\u00b2"

    chunks = [
        make_chunk(
            "chunk-1",
            "This chunk contains Fact A described in full so that a long "
            "sentence is available.",
        ),
        make_chunk(
            "chunk-2",
            "This chunk contains Fact B with supporting text that is also long enough.",
        ),
    ]

    citations = extract_citations_from_response(response, chunks)

    assert len(citations) == 2
    assert citations[0].chunk_id == "chunk-1"
    assert citations[0].citation_number == 1
    assert citations[1].chunk_id == "chunk-2"
    assert citations[1].citation_number == 2
