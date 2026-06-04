"""Application configuration for the Upwork API RAG bot.

This module centralizes environment-variable loading so the rest of the
application can receive validated settings without hardcoding paths, model
names, or API credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHROMA_PATH = BASE_DIR / "chroma_db"
DEFAULT_DOCUMENT_PATH = BASE_DIR / "data" / "upwork_api_reference.pdf"
DEFAULT_API_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
DEFAULT_MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings loaded from environment variables."""

    api_url: str
    api_key: str
    model_name: str
    chroma_db_path: str
    document_path: str
    collection_name: str
    embedding_model_name: str
    chunk_size: int
    chunk_overlap: int
    retriever_k: int
    temperature: float


def _env_value(name: str, default: str) -> str:
    """Return a stripped environment variable value or a safe default.

    The helper keeps empty strings from accidentally overriding useful defaults
    while still allowing reviewers to see exactly where each value comes from.
    """

    value = os.getenv(name, "").strip()
    return value if value else default


def _resolve_path(raw_path: str, default_path: Path) -> str:
    """Resolve a filesystem setting into an absolute path string.

    Relative paths are interpreted from the project root so commands work
    consistently whether they are launched from Streamlit or the terminal.
    """

    candidate = Path(raw_path) if raw_path else default_path
    if not candidate.is_absolute():
        candidate = BASE_DIR / candidate
    return str(candidate.resolve())


def load_settings(require_api_credentials: bool = False) -> Settings:
    """Load and validate project settings from `.env` and process variables.

    Args:
        require_api_credentials: When true, raise an error if the API key is
            missing. Ingestion does not need an LLM key, while answer generation
            does.

    Returns:
        A frozen Settings object used by ingestion, retrieval, and the UI.

    Raises:
        RuntimeError: If LLM credentials are required but absent.
    """

    load_dotenv(BASE_DIR / ".env")

    api_key = os.getenv("API_KEY", "").strip()
    if require_api_credentials and not api_key:
        raise RuntimeError("API_KEY is missing. Add it to your .env file.")

    chroma_path = _resolve_path(
        os.getenv("CHROMA_DB_PATH", ""),
        DEFAULT_CHROMA_PATH,
    )
    document_path = _resolve_path(
        os.getenv("DOCUMENT_PATH", ""),
        DEFAULT_DOCUMENT_PATH,
    )

    # Constants are grouped here to avoid hidden magic values across modules.
    return Settings(
        api_url=_env_value("API_URL", DEFAULT_API_URL),
        api_key=api_key,
        model_name=_env_value("MODEL_NAME", DEFAULT_MODEL_NAME),
        chroma_db_path=chroma_path,
        document_path=document_path,
        collection_name="upwork_api_docs",
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=500,
        chunk_overlap=50,
        retriever_k=3,
        temperature=0.2,
    )
