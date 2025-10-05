"""TEST SCRIPT FOR INGESTION. MUST BE IN ROOT DIRECTORY TO WORK."""

from pathlib import Path

from src.services.ingestion import ingest_files, list_sources

docx_file = Path("/Users/roshnisingh/Downloads/sample.docx")
html_file = Path("/Users/roshnisingh/Downloads/sample.html")

count_docx = ingest_files([docx_file], source_name="sample_docx")
print(f"DOCX Chunks added: {count_docx}")

count_html = ingest_files([html_file], source_name="sample_html")
print(f"HTML Chunks added: {count_html}")

print("Current sources:", list_sources())
