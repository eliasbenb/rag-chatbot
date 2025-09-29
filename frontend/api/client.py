"""HTTP client for the RAG Chatbot FastAPI backend."""

from pathlib import Path

import httpx

from src.routes.api.v1.chat import ChatResponse, Citation
from src.routes.api.v1.health import HealthResponse
from src.routes.api.v1.ingest import (
    IngestDeleteResponse,
    IngestListResponse,
    IngestResponse,
)

__all__ = ["ApiClient"]


class ApiClient:
    """Simple sync client for backend endpoints.

    Args:
        base_url: Base URL of the FastAPI server, e.g., http://localhost:5460/api/v1
    """

    def __init__(self, base_url: str) -> None:
        """Initialize the client with a base URL.

        Args:
            base_url (str): Base URL of the FastAPI server.
        """
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=30)

    def _url(self, path: str) -> str:
        """Construct a full URL for a given path."""
        return f"{self.base_url}/{path.lstrip('/')}"

    def health(self) -> HealthResponse:
        """Ping the health endpoint to check if the backend is alive.

        Returns:
            HealthResponse: The parsed health response.

        Raises:
            httpx.HTTPError: If the request fails or returns a non-2xx status code.
        """
        r = self._client.get(self._url("health"))
        r.raise_for_status()
        return HealthResponse.model_validate_json(r.content)

    def chat(self, query: str) -> ChatResponse:
        """Send a chat request and return the parsed response.

        Args:
            query (str): The user's question.

        Returns:
            ChatResponse: The parsed chat response.

        Raises:
            httpx.HTTPError: If the request fails or returns a non-2xx status code.
        """
        r = self._client.post(self._url("chat"), json={"query": query})
        r.raise_for_status()
        return ChatResponse.model_validate_json(r.content)

    def ingest_text(self, text: str) -> IngestResponse:
        """Ingest plain text into the vector store.

        Args:
            text (str): The text to ingest.

        Returns:
            IngestResponse: The number of chunks ingested.

        Raises:
            httpx.HTTPError: If the request fails or returns a non-2xx status code.
        """
        r = self._client.post(self._url("ingest/text"), params={"text": text})
        r.raise_for_status()
        return IngestResponse.model_validate_json(r.content)

    def ingest_file(self, file_path: Path, original_name: str = None) -> IngestResponse:
        """Ingest a file by uploading multipart form-data.

        Args:
            file_path (Path): Path to the file to ingest.
            original_name (str, optional): Original filename to use as source name.

        Returns:
            IngestResponse: The number of chunks ingested.

        Raises:
            httpx.HTTPError: If the request fails or returns a non-2xx status code.
        """
        with file_path.open("rb") as f:
            filename = original_name or file_path.name
            files = {"file": (filename, f, "application/octet-stream")}
            r = self._client.post(self._url("ingest/file"), files=files)
        r.raise_for_status()
        return IngestResponse.model_validate_json(r.content)

    def list_ingests(self) -> IngestListResponse:
        """List distinct sources and their chunk counts from the vector store.

        Returns:
            IngestListResponse: The list of sources and their chunk counts.
        """
        r = self._client.get(self._url("ingest/list"))
        r.raise_for_status()
        return IngestListResponse.model_validate_json(r.content)

    def delete_by_source(self, source: str) -> IngestDeleteResponse:
        """Delete all chunks with the given source metadata.

        Args:
            source (str): The source metadata to delete.

        Returns:
            IngestDeleteResponse: The result of the delete operation.
        """
        r = self._client.delete(
            self._url("ingest/by-source"), params={"source": source}
        )
        r.raise_for_status()
        return IngestDeleteResponse.model_validate_json(r.content)

    def delete_all(self) -> IngestDeleteResponse:
        """Delete all chunks from the vector store.

        Returns:
            IngestDeleteResponse: The result of the delete operation.
        """
        r = self._client.delete(self._url("ingest/all"))
        r.raise_for_status()
        return IngestDeleteResponse.model_validate_json(r.content)
