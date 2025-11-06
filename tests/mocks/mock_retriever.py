# tests/mocks/mock_retriever.py


class MockRetriever:
    """Simulates the retrieval step in a RAG pipeline.
    Returns pre-defined mock documents instead of querying a database or vector store.
    """

    async def retrieve(self, query: str):
        """Mock the retrieval process for a given query.
        Always returns the same fake documents for consistency in testing.
        """
        return [
            {"id": "doc1", "content": "Mock document 1 about AI."},
            {"id": "doc2", "content": "Mock document 2 about RAG systems."},
        ]
