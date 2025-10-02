"""Chat service with retrieval and LLM integration."""

from collections.abc import Iterable
from textwrap import dedent

from openai import OpenAI

from src.config.settings import get_settings
from src.services.retrieval import (
    RetrievedChunk,
    extract_citations_from_response,
    retrieve,
)

__all__ = ["chat"]


def _format_context(chunks: Iterable[RetrievedChunk]) -> str:
    """Format retrieved chunks into a single context block."""
    lines: list[str] = []
    for i, c in enumerate(chunks, 1):
        # Format with numbered citations for better reference
        src = f" (source: {c.source})" if c.source else ""
        lines.append(f"[{i}] {c.text}{src}")
    return "\n".join(lines)


def chat(query: str) -> dict[str, list[RetrievedChunk] | str | list]:
    """Retrieve context and call chat completions API.

    Args:
        query (str): The user query string.

    Returns:
        dict[str, list[RetrievedChunk] | str | list]: The LLM response, retrieved
            context, and citations.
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
        
        IMPORTANT: When providing information, use numbered citations in your response.
        For each factual statement, add a superscript number (¹, ², ³, etc.) to indicate 
        that the information comes from a specific source. Use sequential numbers for different sources.
        
        Example: "The mitochondria is commonly referred to as the powerhouse of the cell¹, since it produces ATP through cellular respiration²."
        
        Use the context provided to support your statements with numbered citations.
        """  # noqa: E501
    ).strip()

    context_block = _format_context(ctx)
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"

    api_key = s.openai_api_key.get_secret_value() if s.openai_api_key else "sk-no-key"
    client = OpenAI(api_key=api_key, base_url=s.openai_base_url)

    completion = client.chat.completions.create(
        model=s.chat_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    answer = completion.choices[0].message.content or ""

    # Extract citations from the response
    citations = extract_citations_from_response(answer, ctx)

    # TODO: Store chat history? User auth/accounts?

    return {"response": answer, "context": ctx, "citations": citations}
