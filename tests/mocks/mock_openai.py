class MockOpenAIClient:
    """Simulates OpenAI chat completions and embeddings."""

    async def chat(self, messages, model="gpt-4"):
        user_input = messages[-1]["content"]
        return {
            "choices": [{"message": {"content": f"Mock response for: {user_input}"}}]
        }

    async def embeddings(self, text):
        """Return deterministic fake embeddings."""
        return [float(i) for i in range(10)]
