Quick start

1. Create a virtual environment and install dev dependencies. The project
   lists development dependencies in `pyproject.toml` under the `dev` group.

2. Run the whole test suite from the project root:

```bash
pytest -q
```

What the test suite contains

- `tests/conftest.py` — shared fixtures used by many tests:
  - `event_loop`: provides an asyncio loop for async tests.
  - `mock_openai`: injects a small fake `openai` module so tests can control
    the LLM response synchronously or asynchronously.
  - `mock_retriever`: returns a simple, deterministic retriever for tests.

- `tests/mocks/` — tiny mock modules used by tests:
  - `mock_openai.py`: a simple async client returning predictable chat/embedding
    outputs.
  - `mock_retriever.py`: a retriever that always returns the same two fake
    documents.

- Top-level unit tests:
  - `tests/test_openai_mock.py`: checks the `mock_openai` fixture works for
    both sync and async call styles (this verifies the fixture shape, not
    production code behavior).
  - `tests/test_ingestion_and_chat_helpers.py`: exercises real functions in
    `src.services.ingestion` and `src.services.chat` (text chunking, stable
    ID generation, and context formatting).
  - `tests/test_retrieval_citations.py`: exercises real functions in
    `src.services.retrieval` (citation extraction using superscripts, quoted
    text, and sentence matching).

- API and integration-style tests:
  - `tests/api/test_chat_endpoint.py`: runs the FastAPI app in-process and
    posts to `/api/v1/chat`. The test monkeypatches the retrieval and OpenAI
    client so it verifies routing and response shapes without external calls.
  - `tests/integration/test_retriever_integration.py`: a small integration
    test that uses lightweight in-memory fakes for the vector store and the
    embedding function but calls the real `src.services.retrieval.retrieve`
    function so the mapping logic from DB results to `RetrievedChunk` is
    validated.

- Unit tests under `tests/unit/`:
  - `test_retrieval_citations.py`: focused unit tests for the citation
    extraction logic.
  - `test_retrieval_superscript_pattern.py`: ensures superscript markers
    (¹, ², ³...) in model responses map to the correct chunks.
  - `test_retriever.py`: validates the test `mock_retriever` returns the
    expected fake documents (helpful to keep other tests deterministic).

Why tests are organized this way

- Determinism: external systems (OpenAI, chroma, PDF/HTML parsers) are
  mocked or monkeypatched so tests run quickly and reliably in CI and on
  developer machines.
- Layered testing: unit tests cover small functions and edge cases; the API
  test checks routing and response shapes; the small integration test covers
  the retrieval plumbing without requiring a full vector DB.

Notes

- Test run summary (example): `15 passed, 3 warnings` — warnings are
  Pydantic deprecation messages from `src/config/settings.py` and are
  non-blocking.
- If you want to run only fast unit tests (skip integration-style tests):

```bash
pytest -q -m "not integration"
```

- Mark a test or module as integration if you want it excluded from the
  fast run. You can add the marker with:

```python
pytestmark = pytest.mark.integration
# or
@pytest.mark.integration
def test_whatever():
    ...
```

