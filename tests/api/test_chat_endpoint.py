import pytest
from httpx import AsyncClient
from main import app  # Adjust if your FastAPI app lives elsewhere


@pytest.mark.asyncio
# Verify `/api/v1/chat` returns HTTP 200 and includes a `response` field.
async def test_chat_endpoint(monkeypatch):
    import types

    def fake_retrieve(query: str):
        # return empty context so the response comes solely from the mocked LLM
        return []

    class DummyCompletions:
        def create(self, *args, **kwargs):
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        message=types.SimpleNamespace(content="mocked answer")
                    )
                ]
            )

    class DummyChat:
        def __init__(self):
            self.completions = DummyCompletions()

    class DummyOpenAI:
        def __init__(self, api_key=None, base_url=None):
            self.chat = DummyChat()

    import importlib

    chat_module = importlib.import_module("src.services.chat")
    monkeypatch.setattr(chat_module, "retrieve", fake_retrieve)
    # Use raising=False so the attribute is created if it wasn't imported
    # (some import paths may not expose the symbol at module level).
    monkeypatch.setattr(chat_module, "OpenAI", DummyOpenAI, raising=False)

    # Some httpx versions accept `app=` while others require ASGITransport.
    client_kwargs = {"base_url": "http://test"}
    try:
        # Preferred: pass app directly (works with httpx that wraps ASGI)
        async with AsyncClient(app=app, **client_kwargs) as client:
            response = await client.post("/api/v1/chat", json={"query": "Hello"})
    except TypeError:
        # Fallback: create an ASGITransport and pass it via `transport=` if
        # AsyncClient doesn't accept `app=` (older/newer httpx differences).
        from httpx import ASGITransport

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, **client_kwargs) as client:
            response = await client.post("/api/v1/chat", json={"query": "Hello"})

    assert response.status_code == 200
    # The API returns `response` (LLM answer) per ChatResponse model
    assert "response" in response.json()
