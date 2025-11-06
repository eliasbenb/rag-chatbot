"""TEST SCRIPT FOR INGESTION. This file is marked as an integration test.

It performs actual ingestion from local sample files and prints counts.
"""

from pathlib import Path

import pytest

from src.services.ingestion import ingest_files, list_sources


pytestmark = pytest.mark.integration

# These paths are examples used by the original script; they may not exist in CI.
docx_file = Path("/Users/roshnisingh/Downloads/sample.docx")
html_file = Path("/Users/roshnisingh/Downloads/sample.html")

count_docx = ingest_files([docx_file], source_name="sample_docx")
print(f"DOCX Chunks added: {count_docx}")

count_html = ingest_files([html_file], source_name="sample_html")
print(f"HTML Chunks added: {count_html}")

print("Current sources:", list_sources())
