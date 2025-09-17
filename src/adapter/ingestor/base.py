"""Abstract base class for file ingestors."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar


class BaseFileIngestor(ABC):
    """Abstract base class for file ingestors."""

    extensions: ClassVar[set[str]] = set()  # Supported file extensions (lowercase)

    def can_ingest(self, path: Path) -> bool:
        """Whether this ingestor supports the file's extension.

        Args:
            path (Path): The file path to check.

        Returns:
            bool: True if the file extension is supported.
        """
        return path.suffix.lower() in self.extensions

    @abstractmethod
    def load(self, path: Path) -> str:
        """Extract and return text from the file.

        Args:
            path (Path): The file path to load.

        Returns:
            str: The extracted text. Empty string if nothing extractable.
        """
        raise NotImplementedError
