"""Ingestor for plain text files."""

from pathlib import Path
from typing import ClassVar

from src.adapter.ingestor.base import BaseFileIngestor


class PlainTextFileIngestor(BaseFileIngestor):
    """Plain text file ingestor."""

    extensions: ClassVar[set[str]] = {".txt", ".md", ".log"}

    def load(self, path: Path) -> str:
        """Extract text from a plain text file.

        Args:
            path (Path): The file path to load.

        Returns:
            str: The extracted text. Empty string if nothing extractable.
        """
        return path.read_text(encoding="utf-8", errors="ignore")
