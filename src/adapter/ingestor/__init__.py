"""Adapters for ingesting documents into vector DB."""

from src.adapter.ingestor.base import BaseFileIngestor
from src.adapter.ingestor.pdf import PdfFileIngestor
from src.adapter.ingestor.plain import PlainTextFileIngestor

__all__ = ["BaseFileIngestor", "PdfFileIngestor", "PlainTextFileIngestor"]

# TODO: Add more ingestors (e.g., Word, ePub, HTML)
