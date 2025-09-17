"""Ingestor for PDF files."""

from pathlib import Path
from typing import ClassVar

from pypdf import PdfReader

from src.adapter.ingestor.base import BaseFileIngestor


class PdfFileIngestor(BaseFileIngestor):
    """PDF file ingestor using pypdf."""

    extensions: ClassVar[set[str]] = {".pdf"}

    def load(self, path: Path) -> str:
        """Extract text from a PDF file.

        Args:
            path (Path): The file path to load.

        Returns:
            str: The extracted text. Empty string if nothing extractable.
        """
        reader = PdfReader(path)
        pages: list[str] = []
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")

        return "\n\n".join(pages)
