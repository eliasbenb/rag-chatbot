# Verify that the mocked retriever returns a consistent list of documents.

import pytest


@pytest.mark.asyncio
# The mock retriever should return two predictable documents for any query.
async def test_retriever_returns_docs(mock_retriever):
    docs = await mock_retriever.retrieve("AI")
    assert len(docs) == 2
    assert all("Mock document" in d["content"] for d in docs)
