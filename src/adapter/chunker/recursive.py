"""Recursive character text chunking strategy."""

import logging
import re
from collections.abc import Callable
from typing import ClassVar, Optional

from .base import BaseChunker

__all__ = ["RecursiveCharacterChunker"]

logger = logging.getLogger(__name__)


class RecursiveCharacterChunker(BaseChunker):
    """Chunk text recursively by a list of separators.

    This strategy tries to split text by a list of separators, starting
    with the first one. If a resulting chunk is still larger than the
    ``chunk_size``, it is split again using the next separator in the list.
    This process is repeated recursively.

    Once all splits are smaller than ``chunk_size``, they are merged back
    together, respecting the ``chunk_overlap``, to create the
    final list of chunks.
    """

    key: ClassVar[str] = "recursive"

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[list[str]] = None,
        keep_separator: bool = True,
        length_function: Callable[[str], int] = len,
        **kwargs,
    ):
        r"""Initialize the RecursiveCharacterChunker.

        Args:
            chunk_size (int): The maximum size of each chunk (as measured
                by ``length_function``).
            chunk_overlap (int): The amount of overlap between consecutive
                chunks.
            separators (Optional[list[str]]): A list of separator strings
                to try, in order of preference (e.g., ["\n\n", "\n", " "]).
                If None, a default list is used.
            keep_separator (bool): Whether to keep the separators as part
                of the chunk.
            length_function (Callable[[str], int]): Function to measure
                the length of a string (defaults to ``len``).
            **kwargs: Ignored, allows for flexible configuration.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"Chunk overlap ({chunk_overlap}) must be smaller than "
                f"chunk size ({chunk_size})."
            )

        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        # Default separators try to split by paragraph, then line, then space
        self._separators = separators or ["\n\n", "\n", " ", ""]
        self._keep_separator = keep_separator
        self._length_function = length_function

    def chunk(self, text: str) -> list[str]:
        """Split text into a sequence of chunks.

        Args:
            text (str): The input text to chunk.

        Returns:
            list[str]: The list of resulting text chunks.
        """
        # 1. Split the text recursively into small pieces
        splits = self._recursive_split(text, self._separators)

        # 2. Merge the small pieces back together with overlap
        return self._merge_chunks(splits)

    def _split_with_separator(self, text: str, separator: str) -> list[str]:
        """Split text by a single separator."""
        if separator:
            if self._keep_separator:
                # Use regex split to keep the separator
                # This creates a list like ['part1', 'sep', 'part2', 'sep', ...]
                splits = re.split(f"({re.escape(separator)})", text)
                result = []
                # Iterate over pairs (text_part, separator)
                for i in range(0, len(splits), 2):
                    chunk_part = splits[i]
                    if i + 1 < len(splits):  # If there is a following separator
                        chunk_part += splits[i + 1]  # Add it
                    if chunk_part:  # Avoid empty strings
                        result.append(chunk_part)
                return result
            else:
                # Simple split, filter out empty strings
                return [s for s in text.split(separator) if s]
        else:
            # If separator is "", split into individual characters
            return list(text)

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text until chunks are small enough."""
        text_len = self._length_function(text)
        if text_len <= self._chunk_size:
            # Base case: Text is already small enough
            return [text]

        if not separators:
            # Base case: No more separators, but text is still too long
            logger.warning(
                f"Text chunk is too large ({text_len} > {self._chunk_size}) "
                "but no more separators to try. Returning as one chunk."
            )
            return [text]

        # Get the next separator to try
        current_separator = separators[0]
        next_separators = separators[1:]

        splits = self._split_with_separator(text, current_separator)

        # Recurse on the resulting splits
        final_splits = []
        for split in splits:
            split_len = self._length_function(split)
            if split_len <= self._chunk_size:
                final_splits.append(split)
            else:
                # This split is still too big, recurse
                final_splits.extend(
                    self._recursive_split(split, next_separators)
                )
        return final_splits

    def _merge_chunks(self, splits: list[str]) -> list[str]:
        """Merge small splits into final chunks with overlap."""
        final_chunks = []
        current_chunk_splits: list[str] = []
        current_chunk_len = 0

        for split in splits:
            split_len = self._length_function(split)

            if split_len > self._chunk_size:
                # This split is larger than the chunk size, which can happen
                # if _recursive_split hit its base case on a large chunk.
                logger.warning(
                    f"Created a chunk larger than the chunk size: "
                    f"{split_len} > {self._chunk_size}"
                )
                # Finalize the previous chunk
                if current_chunk_splits:
                    final_chunks.append("".join(current_chunk_splits))
                    current_chunk_splits = []
                    current_chunk_len = 0
                # Add this oversized split as its own chunk
                final_chunks.append(split)
                continue

            # Check if adding this split exceeds the chunk size
            if current_chunk_len + split_len > self._chunk_size:
                # Finalize the current chunk
                if current_chunk_splits:
                    final_chunks.append("".join(current_chunk_splits))

                # Start a new chunk, managing overlap
                # Slide the window by dropping splits from the front
                while current_chunk_len > self._chunk_overlap:
                    dropped_split = current_chunk_splits.pop(0)
                    current_chunk_len -= self._length_function(dropped_split)

                # Handle case where new split *still* doesn't fit
                if current_chunk_len + split_len > self._chunk_size:
                    # This happens if (overlap + new_split) > chunk_size
                    # We must drop the old chunk entirely and start fresh
                    if current_chunk_splits:
                        # Add the remaining overlap as its own chunk
                        final_chunks.append("".join(current_chunk_splits))
                    current_chunk_splits = [split]
                    current_chunk_len = split_len
                else:
                    # The new split fits with the overlapped chunk
                    current_chunk_splits.append(split)
                    current_chunk_len += split_len
            else:
                # Add the split to the current chunk
                current_chunk_splits.append(split)
                current_chunk_len += split_len

        # Add the last remaining chunk
        if current_chunk_splits:
            final_chunks.append("".join(current_chunk_splits))

        return final_chunks