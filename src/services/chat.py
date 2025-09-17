"""Chat service with retrieval and LLM integration."""

from collections.abc import Iterable
from textwrap import dedent

from openai import OpenAI

from src.config.settings import get_settings
from src.services.retrieval import RetrievedChunk, retrieve

__all__ = ["chat"]


def _format_context(chunks: Iterable[RetrievedChunk]) -> str:
    """Format retrieved chunks into a single context block."""
    lines: list[str] = []
    for c in chunks:
        # TODO: Better formatting? Maybe the LLM would prefer more academic citations?
        src = f" (source: {c.source})" if c.source else ""
        lines.append(f"- {c.text}{src}")
    return "\n".join(lines)


def chat(query: str) -> dict[str, list[RetrievedChunk] | str]:
    """Retrieve context and call chat completions API.

    Args:
        query (str): The user query string.

    Returns:
        dict[str, list[RetrievedChunk] | str]: The LLM response and retrieved context.
    """
    s = get_settings()

    ctx = retrieve(query)
    # TODO: Is this the best prompt?
    # Source: https://github.com/upstash/docs/blob/23b05c9ec66d4427375d8d929f6793bdacbc74fb/vector/integrations/ai-sdk.mdx#chat-api-route
    system_prompt = dedent(
        """
        You are a helpful RAG assistant. 
        You have the ability to add and retrieve content from your knowledge base.
        Only respond to the user with information found in your knowledge base.
        If no relevant information is found, respond with: "Sorry, I don't know."
        """
    ).strip()

    # TODO: Citations? Formatting?

    context_block = _format_context(ctx)
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

    api_key = s.openai_api_key.get_secret_value() if s.openai_api_key else "sk-no-key"

    client = OpenAI(
        base_url=s.openai_base_url,
        api_key=api_key,
    )

    completion = client.chat.completions.create(
        model=s.chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    answer = completion.choices[0].message.content or ""

    # TODO: Store chat history? User auth/accounts?

    return {"response": answer, "context": ctx}
