"""Application settings."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "ChunkerStrategy",
    "EmbeddingsDevice",
    "LogLevel",
    "Settings",
    "get_settings",
]


class EmbeddingsDevice(StrEnum):
    """Allowed values for embeddings device setting."""

    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"


class LogLevel(StrEnum):
    """Allowed values for logging level setting."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ChunkerStrategy(StrEnum):
    """Allowed ingestion chunker strategies."""

    FIXED = "fixed"
    LLM = "llm"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"


class Settings(BaseSettings):
    """Application settings and authentication configuration."""

    model_config = SettingsConfigDict(
        case_sensitive=False,
        env_prefix="RAG_",
        env_file=".env",
        extra="ignore",
    )

    embeddings_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace model name for local embeddings",
    )
    embeddings_device: EmbeddingsDevice = Field(
        default=EmbeddingsDevice.AUTO,
        description="Device to run embeddings model on: cpu, cuda, mps, or auto",
    )

    chroma_persist_dir: Path = Field(
        default=Path(".chroma"),
        description="Directory to persist Chroma vector store data",
    )

    uploads_dir: Path = Field(
        default=Path("uploads"),
        description="Directory to persist uploaded/ingested source files",
    )

    openai_base_url: str | None = Field(
        default=None,
        description="Base URL for an OpenAI API compatible endpoint",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        description="API key for OpenAI compatible service (if needed)",
    )
    chat_model: str = Field(
        default="gpt-4o-mini",
        description="Model name for chat completions",
    )
    evaluate_model: str = Field(
        default="gpt-4o-mini",
        description="Model name for LLM-driven evaluation",
    )

    top_k: int = Field(
        default=5,
        get=1,
        description="Number of top similar chunks to retrieve",
    )
    chunk_size: int = Field(
        default=800,
        get=2,
        description="Maximum chunk size when splitting documents",
    )
    chunk_overlap: int = Field(
        default=100,
        get=3,
        description="Overlap size between chunks when splitting",
    )
    chunker_strategy: ChunkerStrategy = Field(
        default=ChunkerStrategy.FIXED,
        description="Chunking adapter to use for ingestion",
    )
    semantic_similarity_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold for semantic chunking",
    )
    min_chunk_size: int = Field(
        default=100,
        ge=50,
        description="Minimum size for a valid semantic chunk",
    )

    dev_mode: bool = Field(
        default=False,
        description="Enable development mode with auto-reload and debug features",
    )
    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Logging level",
    )
    web_host: str = Field(
        default="0.0.0.0",
        description="Host for the web server",
    )
    web_port: int = Field(
        default=5460,
        description="Port for the web server",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Lazy-load and cache a singleton settings instance.

    Returns:
        Settings: The cached settings instance.
    """
    return Settings()
