"""Semantic chunking adapter implementation."""

import re
from dataclasses import dataclass, field
from typing import Any

import importlib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.adapter.chunker.base import BaseChunker
from src.config.settings import get_settings

__all__ = ["SemanticChunker"]


@dataclass(slots=True)
class SemanticChunker(BaseChunker):
    """Semantic chunker that groups related sentences based on semantic similarity."""

    key = "semantic"

    size: int
    overlap: int = 0
    similarity_threshold: float = 0.7
    min_chunk_size: int = 100
    nlp: Any | None = field(default=None, repr=False)
    embedding_model: SentenceTransformer | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Initialize spaCy and sentence transformer models."""
        self.size = max(0, int(self.size))
        self.overlap = max(0, int(self.overlap))
        self.similarity_threshold = max(0.0, min(1.0, float(self.similarity_threshold)))
        self.min_chunk_size = max(50, int(self.min_chunk_size))

        if self.size > 0 and self.overlap >= self.size:
            self.overlap = self.size - 1

        if self.nlp is None:
            try:
                spacy = importlib.import_module("spacy")
                self.nlp = spacy.load("en_core_web_sm")
            except OSError as exc:
                raise RuntimeError(
                    "spaCy model 'en_core_web_sm' is required. "
                    "Install it with: python -m spacy download en_core_web_sm"
                ) from exc

        if self.embedding_model is None:
            settings = get_settings()
            self.embedding_model = SentenceTransformer(settings.embeddings_model)

    def chunk(self, text: str) -> list[str]:
        """Chunk text using semantic similarity."""
        if not text or not text.strip():
            return []

        text = re.sub(r"\s+", " ", text.strip())
        sentences = self._split_into_sentences(text)

        if not sentences:
            return []

        if len(text) <= self.size:
            return [text]

        sentence_groups = self._group_sentences_semantically(sentences)
        chunks = self._merge_groups_into_chunks(sentence_groups)

        final_chunks = []
        for chunk in chunks:
            if len(chunk.strip()) >= self.min_chunk_size:
                final_chunks.append(chunk.strip())

        return final_chunks

    def _split_into_sentences(self, text: str) -> list[str]:
        """Split text into sentences using spaCy."""
        if self.nlp is None:
            return []
        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents]

        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:
                cleaned_sentences.append(sentence)

        return cleaned_sentences

    def _get_sentence_embeddings(self, sentences: list[str]) -> np.ndarray:
        """Get embeddings for a list of sentences using sentence-transformers."""
        if self.embedding_model is None:
            return np.array([])
        return self.embedding_model.encode(sentences)

    def _calculate_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """Calculate cosine similarity matrix between sentence embeddings."""
        return cosine_similarity(embeddings)

    def _group_sentences_semantically(self, sentences: list[str]) -> list[list[str]]:
        """Group sentences based on semantic similarity."""
        if len(sentences) <= 1:
            return [sentences] if sentences else []

        embeddings = self._get_sentence_embeddings(sentences)
        similarity_matrix = self._calculate_similarity_matrix(embeddings)

        groups = []
        used_indices = set()

        for i, sentence in enumerate(sentences):
            if i in used_indices:
                continue

            current_group = [sentence]
            used_indices.add(i)

            for j in range(i + 1, len(sentences)):
                if j in used_indices:
                    continue

                similarity = similarity_matrix[i][j]

                if similarity >= self.similarity_threshold:
                    current_group.append(sentences[j])
                    used_indices.add(j)

            groups.append(current_group)

        return groups

    def _recursive_split_text(self, text: str, separators: list[str] | None = None) -> list[str]:
        """Recursively split text using a hierarchy of separators."""
        if separators is None:
            separators = ["\n\n", "\n", ". ", " ", ""]

        if not text or len(text) <= self.size:
            return [text] if text else []

        chunks = []
        current_text = text

        for separator in separators:
            if separator == "":
                while len(current_text) > self.size:
                    chunk = current_text[: self.size]
                    chunks.append(chunk)
                    current_text = current_text[self.size - self.overlap :]
                if current_text:
                    chunks.append(current_text)
                break

            if separator in current_text:
                parts = current_text.split(separator)
                temp_chunks = []

                for part in parts:
                    if len(part) <= self.size:
                        temp_chunks.append(part)
                    else:
                        remaining_separators = separators[separators.index(separator) + 1 :]
                        sub_chunks = self._recursive_split_text(part, remaining_separators)
                        temp_chunks.extend(sub_chunks)

                final_chunks = []
                current_chunk = ""

                for chunk in temp_chunks:
                    if len(current_chunk + separator + chunk) <= self.size:
                        if current_chunk:
                            current_chunk += separator + chunk
                        else:
                            current_chunk = chunk
                    else:
                        if current_chunk:
                            final_chunks.append(current_chunk)
                        current_chunk = chunk

                if current_chunk:
                    final_chunks.append(current_chunk)

                chunks = final_chunks
                break

        return chunks

    def _merge_groups_into_chunks(self, groups: list[list[str]]) -> list[str]:
        """Merge sentence groups into chunks of appropriate size."""
        chunks = []

        for group in groups:
            group_text = " ".join(group)

            if len(group_text) < self.min_chunk_size and len(chunks) > 0:
                chunks[-1] += " " + group_text
            elif len(group_text) > self.size:
                sub_chunks = self._recursive_split_text(group_text)
                chunks.extend(sub_chunks)
            else:
                chunks.append(group_text)

        return chunks
