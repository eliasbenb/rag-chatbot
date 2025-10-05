"""Ingestor for HTML files."""

from pathlib import Path
from typing import ClassVar

from bs4 import BeautifulSoup

from src.adapter.ingestor.base import BaseFileIngestor


class HtmlFileIngestor(BaseFileIngestor):
    """Ingestor for .html or .htm files."""

    extensions: ClassVar[set[str]] = {".html", ".htm"}

    def load(self, path: Path) -> str:
        """Extract text from a docx file.

        Args:
            path (Path): The file path to load.

        Returns:
            str: Text from the .html or htm file.
        """
        # with open(path, "r", encoding="utf-8") as f:
        #     html = f.read()
        # soup = BeautifulSoup(html, "html.parser")
        # for tag in soup(["script", "style", "noscript"]):
        #     tag.extract()
        # return soup.get_text(separator="\n", strip=True)
        try:
            with open(path, encoding="utf-8") as f:
                soup = BeautifulSoup(f, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            return text.strip()
        except Exception as e:
            print(f"[WARN] Failed to parse HTML {path}: {e}")
            return ""
