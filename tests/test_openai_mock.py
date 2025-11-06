import asyncio


# Test that the synchronous ChatCompletion.create mock returns the expected content.
def test_sync_openai_mock(mock_openai):
    mock_openai.ChatCompletion._response = "hello sync"
    result = mock_openai.ChatCompletion.create(
        model="gpt-test",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert hasattr(result, "choices")
    assert result.choices[0].message["content"] == "hello sync"


# Test that the asynchronous ChatCompletion.acreate mock works when run with asyncio.run.
def test_async_openai_mock_via_asyncio_run(mock_openai):
    mock_openai.ChatCompletion._response = "hello async"
    result = asyncio.run(
        mock_openai.ChatCompletion.acreate(
            model="gpt-test",
            messages=[{"role": "user", "content": "hi"}],
        )
    )
    assert result.choices[0].message["content"] == "hello async"
