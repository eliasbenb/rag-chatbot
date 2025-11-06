# Small integration-style test for the retriever using lightweight fakes.

from src.services import retrieval
from src.services.retrieval import retrieve


class _FakeCollection:
    def query(self, query_texts, n_results):
        # Return a structure matching the shape `retrieve` expects.
        return {
            "ids": [["fake-1", "fake-2"]],
            "documents": [
                [
                    "Fake document about apples.",
                    "Fake document about bananas.",
                ]
            ],
            "distances": [[0.05, 0.2]],
            "metadatas": [[{"source": "docA"}, {"source": "docB"}]],
        }


class _FakeClient:
    def __init__(self, *args, **kwargs):
        # Accept the same constructor signature as the real client.
        pass

    def get_or_create_collection(self, name, metadata=None, embedding_function=None):
        # Return a fake collection that implements `query`.
        return _FakeCollection()


class _FakeEmbedFn:
    def __init__(self, *args, **kwargs):
        # Embedding function is not actually used in the fake client; we just
        # provide a lightweight object so `retrieve` can construct it.
        self.model_name = kwargs.get("model_name") if kwargs else None


# Test that retrieve() maps fake collection query results to RetrievedChunk objects.
def test_retrieve_with_inmemory_fakes(monkeypatch):
    monkeypatch.setattr(retrieval.chromadb, "PersistentClient", _FakeClient)
    monkeypatch.setattr(
        retrieval.embedding_functions,
        "SentenceTransformerEmbeddingFunction",
        _FakeEmbedFn,
    )

    chunks = retrieve("some query")

    # Basic sanity checks on the mapped output
    assert isinstance(chunks, list)
    assert len(chunks) == 2

    first = chunks[0]
    assert first.id == "fake-1"
    assert "apples" in first.text
    assert first.source == "docA"
    assert isinstance(first.score, float)

    second = chunks[1]
    assert second.id == "fake-2"
    assert "bananas" in second.text
    assert second.source == "docB"
