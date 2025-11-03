"""LLM chunker implementation."""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from openai import Client as OpenAIClient
from openai import OpenAI

from src.adapter.chunker.base import BaseChunker

__all__ = ["LLMChunker"]


@dataclass(slots=True)
class LLMChunker(BaseChunker):
    """Chunk text by delegating grouping decisions to an LLM.

    Important note: when submitting queries to the LLM, instead of expecting the LLM
    to respond in full sentences, we instead wrap each sentence in unique numeric tags.
    We do this to help the LLM identify sentence boundaries more easily. It also
    greatly reduces the tokens consumed in the response since each chunk can be
    simplified to just the numeric tags rather than repeating the full sentences.
    """

    key = "llm"

    model: str
    api_key: str | None
    base_url: str | None = None
    target_size: int = 800
    overlap: int = 100
    max_input_chars: int = 20000
    client: OpenAIClient | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Normalise configuration and lazily prepare the OpenAI client."""
        self.target_size = max(0, int(self.target_size))
        self.overlap = max(0, int(self.overlap))
        self.max_input_chars = max(0, int(self.max_input_chars)) or 20000

        if self.client is None and self.api_key:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chunk(self, text: str) -> list[str]:
        """Return sentence groups defined by an LLM plan.

        Args:
            text (str): The input text to chunk.

        Returns:
            list[str]: The list of resulting text chunks.
        """
        cleaned = text.strip()
        if not cleaned:
            return []

        sentences = self._split_sentences(cleaned)
        if not sentences:
            return []

        plan = self._generate_plan(sentences)
        if not plan:
            return self._group_sentences_locally(sentences)

        chunks = self._reconstruct_chunks(plan, sentences)
        return chunks if chunks else self._group_sentences_locally(sentences)

    def _generate_plan(self, sentences: Sequence[str]) -> list[list[int]]:
        """Generate a chunking plan from the LLM for the sentences."""
        tag_lengths = [
            len(f"<{idx}>{sentence}</{idx}>")
            for idx, sentence in enumerate(sentences, start=1)
        ]
        total = len(sentences)
        plans: list[list[int]] = []
        start = 0

        while start < total:
            end = start
            char_count = 0
            while end < total:
                candidate = tag_lengths[end] + (1 if end > start else 0)
                if char_count + candidate > self.max_input_chars and end > start:
                    break
                char_count += candidate
                end += 1
                if char_count >= self.max_input_chars:
                    break

            if end == start:
                end += 1

            numbered = self._format_numbered(sentences[start:end], start=start + 1)
            allowed_ids = range(start + 1, end + 1)
            window_plan = self._request_plan(numbered, allowed_ids)
            if not window_plan:
                return []
            plans.extend(window_plan)
            start = end

        return plans

    def _request_plan(
        self, numbered_text: str, allowed_ids: Iterable[int]
    ) -> list[list[int]]:
        """Request a chunking plan from the LLM for the numbered text."""
        client = self.client
        if client is None:
            return []

        valid_ids = {int(item) for item in allowed_ids}
        if not valid_ids:
            return []

        prompt = (
            "You receive text that has every sentence wrapped in numeric tags. "
            "Create sequential chunks of sentences around "
            f"{self.target_size} characters with up to "
            f"{self.overlap} characters of overlap. "
            "Keep semantically related sentences together. "
            "Return only JSON - a list of lists of sentence identifiers."
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You produce chunking plans."},
                    {
                        "role": "user",
                        "content": (
                            f"{prompt}\n\nDocument:\n{numbered_text}\n\n"
                            "Example output: [[1, 2, 3], [4, 5]]. Only output JSON."
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=min(1024, len(valid_ids) * 12),
            )
        except Exception:
            return []

        content = ""
        try:
            if response.choices:
                content = response.choices[0].message.content or ""
        except Exception:
            return []

        return self._parse_plan(content, valid_ids)

    def _parse_plan(self, content: str, valid_ids: set[int]) -> list[list[int]]:
        """Parse the LLM response into a chunking plan."""
        content = content.strip()
        if not content:
            return []

        plan = self._parse_json_plan(content, valid_ids)
        if plan:
            return plan
        return self._parse_numeric_plan(content, valid_ids)

    def _parse_json_plan(self, content: str, valid_ids: set[int]) -> list[list[int]]:
        """Attempt to parse the plan as JSON."""
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return []

        if not isinstance(data, list):
            return []

        plan: list[list[int]] = []
        for group in data:
            if not isinstance(group, Iterable):
                continue
            collected: list[int] = []
            seen: set[int] = set()
            for item in group:
                if isinstance(item, int) and item in valid_ids and item not in seen:
                    collected.append(item)
                    seen.add(item)
            if collected:
                plan.append(collected)
        return plan

    def _parse_numeric_plan(self, content: str, valid_ids: set[int]) -> list[list[int]]:
        """Fallback plan parsing by extracting numbers from lines."""
        plan: list[list[int]] = []
        for line in content.splitlines():
            ids = [int(match) for match in re.findall(r"\d+", line)]
            filtered = [i for i in ids if i in valid_ids]
            if filtered:
                plan.append(self._deduplicate_preserve_order(filtered))
        return plan

    def _reconstruct_chunks(
        self, plan: Sequence[Sequence[int]], sentences: Sequence[str]
    ) -> list[str]:
        """Rebuild text chunks from sentence ID groups in the plan."""
        id_to_sentence = {
            idx: sentence for idx, sentence in enumerate(sentences, start=1)
        }
        chunks: list[str] = []
        covered: set[int] = set()

        for raw_group in plan:
            group = self._deduplicate_preserve_order(raw_group)
            if not group:
                continue
            ordered = sorted(group)
            chunk_sentences = [
                id_to_sentence[i] for i in ordered if i in id_to_sentence
            ]
            if chunk_sentences:
                chunks.append(" ".join(chunk_sentences))
                covered.update(ordered)

        if len(covered) < len(sentences):
            for idx, sentence in enumerate(sentences, start=1):
                if idx not in covered:
                    chunks.append(sentence)
        return chunks

    def _group_sentences_locally(self, sentences: Sequence[str]) -> list[str]:
        """Group sentences into chunks based on local character counts."""
        if not sentences:
            return []

        if self.target_size <= 0:
            return [" ".join(sentences)]

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            addition = len(sentence) if not current else len(sentence) + 1
            if current and current_len + addition > self.target_size:
                chunks.append(" ".join(current))
                if self.overlap > 0:
                    current = self._take_overlap_tail(current)
                    current_len = self._sentences_char_length(current)
                    if current and current_len + addition > self.target_size:
                        current = []
                        current_len = 0
                else:
                    current = []
                    current_len = 0

            if not current:
                current = [sentence]
                current_len = len(sentence)
            else:
                current.append(sentence)
                current_len += addition

        if current:
            chunks.append(" ".join(current))

        return chunks

    def _take_overlap_tail(self, sentences: Sequence[str]) -> list[str]:
        """Return the trailing sentences that fit within the overlap limit."""
        if self.overlap <= 0 or not sentences:
            return []

        collected: list[str] = []
        total = 0
        for sentence in reversed(sentences):
            extra = len(sentence) + (1 if collected else 0)
            collected.append(sentence)
            total += extra
            if total >= self.overlap:
                break
        collected.reverse()
        return collected

    @staticmethod
    def _sentences_char_length(sentences: Sequence[str]) -> int:
        """Return the total character length of the sentences including spaces."""
        if not sentences:
            return 0

        length = sum(len(sentence) for sentence in sentences)
        # Add spaces between sentences
        if len(sentences) > 1:
            length += len(sentences) - 1

        return length

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences using simple heuristics (regex)."""
        raw = re.split(r"(?<=[.!?])\s+", text)
        sentences = [segment.strip() for segment in raw if segment.strip()]
        if sentences:
            return sentences

        paragraphs = [
            part.strip() for part in re.split(r"\n{2,}", text) if part.strip()
        ]
        if len(paragraphs) > 1:
            return paragraphs

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return lines if lines else [text]

    @staticmethod
    def _format_numbered(sentences: Sequence[str], start: int = 1) -> str:
        """Return sentences wrapped in numbered tags."""
        return "\n".join(
            f"<{idx}>{sentence}</{idx}>"
            for idx, sentence in enumerate(sentences, start=start)
        )

    @staticmethod
    def _deduplicate_preserve_order(values: Iterable[int]) -> list[int]:
        """Return a list of unique integers preserving their original order."""
        seen: set[int] = set()
        result: list[int] = []
        for value in values:
            if value not in seen:
                seen.add(value)
                result.append(int(value))
        return result
