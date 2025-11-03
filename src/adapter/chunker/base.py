"""Base classes and helpers for chunking strategies."""

from abc import ABC, abstractmethod
from typing import ClassVar

__all__ = [
    "BaseChunker",
    "create_chunker",
    "get_chunker_class",
    "list_chunker_keys",
    "register_chunker",
]


class BaseChunker(ABC):
    """Abstract base class for text chunking adapters."""

    key: ClassVar[str | None] = None

    def __init_subclass__(cls, **kwargs):
        """Register concrete subclasses by their chunker key."""
        super().__init_subclass__(**kwargs)
        key = getattr(cls, "key", None)
        if key:
            register_chunker(key, cls)

    @abstractmethod
    def chunk(self, text: str) -> list[str]:
        """Split text into a sequence of chunks.

        Args:
            text (str): The input text to chunk.

        Returns:
            list[str]: The list of resulting text chunks.
        """
        raise NotImplementedError


_registry: dict[str, type[BaseChunker]] = {}


def register_chunker(key: str, chunker_cls: type[BaseChunker]) -> None:
    """Register a chunker class under ``key``.

    Args:
        key (str): The unique key for the chunker.
        chunker_cls (type[BaseChunker]): The chunker class to register.

    Raises:
        ValueError: If the key is already registered with a different class.
    """
    existing = _registry.get(key)
    if existing is not None and existing is not chunker_cls:
        signature = (existing.__module__, existing.__name__)
        candidate = (chunker_cls.__module__, chunker_cls.__name__)
        if signature != candidate:
            raise ValueError(f"Chunker key already registered: {key}")
    _registry[key] = chunker_cls


def get_chunker_class(key: str) -> type[BaseChunker] | None:
    """Return the registered chunker class for ``key`` if available.

    Args:
        key (str): The unique key for the chunker.

    Returns:
        type[BaseChunker] | None: The chunker class if found, else None.
    """
    return _registry.get(key)


def create_chunker(key: str, **kwargs) -> BaseChunker:
    """Instantiate the chunker registered under ``key`` with ``kwargs``.

    Args:
        key (str): The unique key for the chunker.
        **kwargs: Configuration parameters for the chunker.

    Returns:
        BaseChunker: An instance of the requested chunker.

    Raises:
        KeyError: If no chunker is registered under ``key``.
    """
    chunker_cls = get_chunker_class(key)
    if chunker_cls is None:
        raise KeyError(f"Unknown chunker key: {key}")
    return chunker_cls(**kwargs)


def list_chunker_keys() -> list[str]:
    """Return all registered chunker keys.

    Returns:
        list[str]: Sorted list of registered chunker keys.
    """
    return sorted(_registry)
