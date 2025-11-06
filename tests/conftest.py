# Test fixtures for the project.
#
# This module provides a small asyncio event loop fixture and a mock for the
# `openai` module used by the application. The mock exposes a minimal
# ChatCompletion-like interface with both sync (`create`) and async (`acreate`)
# methods.

import asyncio
import types

import pytest


@pytest.fixture(scope="session")
def event_loop():
    """Create and return an event loop for use in async tests.

    This fixture mirrors the behavior expected by pytest-asyncio's
    `event_loop` fixture when asyncio_mode="auto" is used.
    """
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


class MockOpenAIChat:
    # Minimal mock providing ChatCompletion-like behavior.
    #
    # The mock returns an object with a `choices` attribute containing a single
    # choice whose `.message` is a dict with `role` and `content` keys. Both a
    # synchronous `create` and asynchronous `acreate` are available.

    def __init__(self, response: str = "mocked reply"):
        # Initialize the mock with a default response string.
        self._response = response

    def create(self, *args, **kwargs):
        # Synchronous create imitation returning a choices-like object.
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message={"role": "assistant", "content": self._response}
                )
            ]
        )

    async def acreate(self, *args, **kwargs):
        # Asynchronous create imitation; yields control once then returns.
        await asyncio.sleep(0)
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    message={"role": "assistant", "content": self._response}
                )
            ]
        )


@pytest.fixture
def mock_openai(monkeypatch):
    # Inject a fake `openai` module into sys.modules.
    #
    # Tests can mutate `mock_openai.ChatCompletion._response` to change the
    # returned content.
    mock_module = types.SimpleNamespace()
    mock_module.ChatCompletion = MockOpenAIChat()
    mock_module.chat = mock_module.ChatCompletion
    monkeypatch.setitem(__import__("sys").modules, "openai", mock_module)
    return mock_module


@pytest.fixture
def mock_retriever():
    # Provide a simple MockRetriever instance from tests.mocks.mock_retriever.
    #
    # The fixture attempts both absolute and relative imports to be robust in
    # different test invocation contexts.
    try:
        from tests.mocks.mock_retriever import MockRetriever

        return MockRetriever()
    except Exception:
        # If the tests package import path differs, try alternative import
        from .mocks.mock_retriever import MockRetriever as _MR

        return _MR()
