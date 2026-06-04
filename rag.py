"""Retrieval utilities for the Upwork API documentation RAG pipeline.

This module owns the embedding function, ChromaDB lifecycle (build, load,
save), and the semantic retrieval step that feeds grounded context into the
prompt builder.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from config import Settings, load_settings


logger = logging.getLogger(__name__)

# Chunks with an L2 distance above this threshold are considered too
# weakly related to the query to produce a grounded answer.  ChromaDB
# returns raw L2 (Euclidean) distances where *lower is better*.
# Empirical calibration on this document set:
#   - In-scope queries:    0.78 – 1.05
#   - Out-of-scope queries: 1.30+
# A threshold of 1.20 comfortably separates the two groups.
MAX_DISTANCE_THRESHOLD = 1.20


def create_embeddings(settings: Optional[Settings] = None) -> HuggingFaceEmbeddings:
    """Create the configured sentence-transformers embedding function.

    Uses ``sentence-transformers/all-MiniLM-L6-v2`` to generate dense
    384-dimensional embeddings locally, avoiding any hosted embedding API.

    Args:
        settings: Optional settings object, useful for dependency injection
            in tests.

    Returns:
        A HuggingFaceEmbeddings instance ready for ChromaDB ingestion and
        retrieval.
    """

    active_settings = settings or load_settings()

    # Normalized embeddings improve cosine-style similarity comparisons.
    return HuggingFaceEmbeddings(
        model_name=active_settings.embedding_model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(
    documents: Sequence[Document],
    settings: Optional[Settings] = None,
) -> Chroma:
    """Create and persist a ChromaDB vector store from document chunks.

    If a collection already exists at the configured path it is deleted
    first so ingestion always produces a clean, reproducible store.

    Args:
        documents: Chunked documentation documents to embed and store.
        settings: Optional settings object, useful for tests.

    Returns:
        A persisted Chroma vector store ready for retrieval.

    Raises:
        ValueError: If no documents are supplied.
    """

    if not documents:
        raise ValueError("Cannot create a vector store without documents.")

    active_settings = settings or load_settings()
    persist_path = Path(active_settings.chroma_db_path)
    persist_path.mkdir(parents=True, exist_ok=True)
    embedding_function = create_embeddings(active_settings)

    # Delete any existing collection to ensure a clean rebuild.
    try:
        existing_store = Chroma(
            persist_directory=str(persist_path),
            embedding_function=embedding_function,
            collection_name=active_settings.collection_name,
        )
        existing_store.delete_collection()
    except Exception:
        # A missing collection is expected on the first ingestion run.
        pass

    # Chroma persists locally so ingestion is not repeated for every question.
    vector_store = Chroma.from_documents(
        documents=list(documents),
        embedding=embedding_function,
        persist_directory=str(persist_path),
        collection_name=active_settings.collection_name,
    )

    save_vector_store(vector_store)
    return vector_store


def save_vector_store(vector_store: Chroma) -> None:
    """Persist a Chroma vector store to disk.

    Newer versions of ``langchain-chroma`` persist automatically, but this
    explicit call guarantees data is flushed for older versions and makes
    the persistence step visible in the codebase.

    Args:
        vector_store: An in-memory Chroma vector store to persist.
    """

    if hasattr(vector_store, "persist"):
        vector_store.persist()
        logger.info("ChromaDB vector store persisted to disk.")
    else:
        # langchain-chroma >= 0.1.2 auto-persists; log for transparency.
        logger.info("ChromaDB auto-persistence active; no manual flush needed.")


def load_vector_store(settings: Optional[Settings] = None) -> Chroma:
    """Load an existing persisted ChromaDB vector store.

    Args:
        settings: Optional settings object, useful for tests.

    Returns:
        A Chroma vector store connected to the persisted collection.

    Raises:
        FileNotFoundError: If the Chroma directory does not exist.
    """

    active_settings = settings or load_settings()
    persist_path = Path(active_settings.chroma_db_path)
    if not persist_path.exists():
        raise FileNotFoundError(
            f"ChromaDB path does not exist: {persist_path}. "
            "Run `python ingest.py` first."
        )

    # Loading uses the same embedding function so queries and documents align.
    return Chroma(
        persist_directory=str(persist_path),
        embedding_function=create_embeddings(active_settings),
        collection_name=active_settings.collection_name,
    )


def retrieve_documents(
    query: str,
    vector_store: Optional[Chroma] = None,
    settings: Optional[Settings] = None,
) -> List[Document]:
    """Retrieve the top-K relevant documentation chunks for a query.

    This function implements an **explicit hallucination guard** at the
    retrieval layer: it uses ``similarity_search_with_score`` to obtain
    raw L2 distances and filters out any chunk whose distance exceeds
    ``MAX_DISTANCE_THRESHOLD``.  When no chunk passes the filter the
    caller receives an empty list, which signals the prompt builder (and
    ultimately the LLM) to return the fallback "not found" response
    instead of attempting a speculative answer.

    Args:
        query: Developer question to search for semantically.
        vector_store: Optional preloaded Chroma store for UI caching.
        settings: Optional settings object, useful for tests.

    Returns:
        The top matching chunks (with metadata), filtered by distance.
        May be empty when no sufficiently relevant chunk is found.

    Raises:
        ValueError: If the query is blank.
    """

    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Query cannot be empty.")

    active_settings = settings or load_settings()
    active_store = vector_store or load_vector_store(active_settings)

    # similarity_search_with_score returns raw L2 distances (lower = better).
    # This is more reliable across ChromaDB / langchain-chroma versions than
    # similarity_search_with_relevance_scores, which can return values
    # outside 0-1 depending on the distance function and normalization.
    results_with_distances: List[Tuple[Document, float]] = (
        active_store.similarity_search_with_score(
            cleaned_query,
            k=active_settings.retriever_k,
        )
    )

    # --- Hallucination guard ---
    # Filter out chunks whose L2 distance exceeds the threshold.
    # When every chunk is too distant the empty list tells the prompt
    # builder to use the fallback response.
    filtered_documents: List[Document] = []
    for document, distance in results_with_distances:
        if distance <= MAX_DISTANCE_THRESHOLD:
            filtered_documents.append(document)
            logger.debug(
                "Accepted chunk (distance=%.3f): %s…",
                distance,
                document.page_content[:80],
            )
        else:
            logger.debug(
                "Rejected chunk (distance=%.3f > %.2f threshold): %s…",
                distance,
                MAX_DISTANCE_THRESHOLD,
                document.page_content[:80],
            )

    if not filtered_documents:
        logger.warning(
            "All retrieved chunks exceeded the distance threshold (%.2f). "
            "The fallback response will be used.",
            MAX_DISTANCE_THRESHOLD,
        )

    return filtered_documents
