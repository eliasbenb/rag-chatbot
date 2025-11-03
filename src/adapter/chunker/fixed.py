"""Fixed-length chunker implementation."""

from dataclasses import dataclass

from src.adapter.chunker.base import BaseChunker

__all__ = ["FixedLengthChunker"]


@dataclass(slots=True)
class FixedLengthChunker(BaseChunker):
    """Chunk text by character count with controlled overlap."""

    key = "fixed"

    size: int
    overlap: int = 0

    def __post_init__(self) -> None:
        """Normalize configuration values after dataclass init."""
        # Clamp negative values to sensible defaults.
        self.size = max(0, int(self.size))
        self.overlap = max(0, int(self.overlap))
        if self.size > 0 and self.overlap >= self.size:
            self.overlap = self.size - 1

    def chunk(self, text: str) -> list[str]:
        """Return fixed-size chunks with configured overlap."""
        data = text
        if not data or not data.strip():
            return []
        if self.size <= 0:
            cleaned = data.strip()
            return [cleaned] if cleaned else []

        chunks: list[str] = []
        start = 0
        length = len(data)
        overlap = self.overlap

        while start < length:
            end = min(start + self.size, length)
            piece = data[start:end].strip()
            if piece:
                chunks.append(piece)
            if end == length:
                break
            next_start = end - overlap if overlap > 0 else end
            if next_start <= start:
                next_start = end
            start = next_start

        return chunks
