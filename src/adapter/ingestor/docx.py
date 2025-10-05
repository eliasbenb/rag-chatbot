"""Ingestor for DOCX files."""

from pathlib import Path

#from docx import Document
import docx

from src.adapter.ingestor.base import BaseFileIngestor


class DocxFileIngestor(BaseFileIngestor):
    """Ingestor for .docx (Microsoft Word) documents."""

    def can_ingest(self, path: Path) -> bool:
        """Check if the file is a docx file.

        Args:
            path (Path): The file path to load.

        Returns:
            bool: true if the file ends in .docx or false if it does not end in .docx
        """
        return path.suffix.lower() == ".docx"

    def load(self, path: Path) -> str:
        """Extract text from a docx file.

        Args:
            path (Path): The file path to load.

        Returns:
            str: Text from the .docx file.
        """
        # document = Document(path)
        # paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        # return "\n".join(paragraphs)
        try:
            doc = docx.Document(path)
            text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            return text.strip()
        except Exception as e:
            print(f"[WARN] Failed to parse DOCX {path}: {e}")
            return ""