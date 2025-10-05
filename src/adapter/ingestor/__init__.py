"""Adapters for ingesting documents into vector DB."""

from src.adapter.ingestor.base import BaseFileIngestor
from src.adapter.ingestor.docx import DocxFileIngestor
from src.adapter.ingestor.html import HtmlFileIngestor
from src.adapter.ingestor.pdf import PdfFileIngestor
from src.adapter.ingestor.plain import PlainTextFileIngestor

__all__ = ["BaseFileIngestor", 
           "DocxFileIngestor", 
           "HtmlFileIngestor", 
           "PdfFileIngestor", 
           "PlainTextFileIngestor"]

# TODO: Add more ingestors (e.g., Word, ePub, HTML)
