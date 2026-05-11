"""
config.py — Centralized configuration loader for the Healthcare AI Assistant.
All configuration values are loaded from environment variables / .env file.
"""

import os
import logging
from dotenv import load_dotenv

# Load .env file from the project root
load_dotenv()

logger = logging.getLogger(__name__)


class Settings:
    """Application settings loaded from environment variables."""

    # Ollama LLM configuration
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2")

    # Embedding model configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Vector store configuration
    CHROMA_PATH: str = os.getenv("CHROMA_PATH", "./vector_store")

    # Data path configuration
    DATA_PATH: str = os.getenv("DATA_PATH", "./data")

    # Text chunking configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Retrieval configuration
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "3"))


# Singleton instance
settings = Settings()

logger.debug(
    "Configuration loaded: model=%s, embedding=%s, chroma_path=%s",
    settings.OLLAMA_MODEL,
    settings.EMBEDDING_MODEL,
    settings.CHROMA_PATH,
)
