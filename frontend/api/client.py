"""HTTP client for the RAG Chatbot FastAPI backend."""

from pathlib import Path

import httpx

from src.routes.api.v1.chat import ChatResponse
from src.routes.api.v1.health import HealthResponse
from src.routes.api.v1.ingest import IngestResponse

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

    def ingest_file(self, file_path: Path) -> IngestResponse:
        """Ingest a file by uploading multipart form-data.

        Args:
            file_path (Path): Path to the file to ingest.

        Returns:
            IngestResponse: The number of chunks ingested.

        Raises:
            httpx.HTTPError: If the request fails or returns a non-2xx status code.
        """
        with file_path.open("rb") as f:
            files = {"file": (file_path.name, f, "application/octet-stream")}
            r = self._client.post(self._url("ingest/file"), files=files)
        r.raise_for_status()
        return IngestResponse.model_validate_json(r.content)
