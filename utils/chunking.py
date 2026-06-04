"""Document chunking utilities for technical documentation.

The RAG pipeline uses 500-character chunks with 50 characters of overlap.
Overlap preserves context when important information spans chunk boundaries.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_text_splitter(
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> RecursiveCharacterTextSplitter:
    """Create the configured LangChain recursive text splitter.

    Args:
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters repeated between adjacent chunks.

    Returns:
        A RecursiveCharacterTextSplitter configured for technical PDF text.

    Raises:
        ValueError: If chunk settings are invalid.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    # Recursive splitting tries larger boundaries first, then smaller ones.
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )


def create_chunks(
    text: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Document]:
    """Split raw documentation text into LangChain Document chunks.

    Args:
        text: Full text extracted from the Upwork API documentation PDF.
        source: Human-readable source identifier stored in metadata.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters repeated across chunk boundaries.

    Returns:
        A list of Document objects with source metadata.

    Raises:
        ValueError: If the extracted text is empty.
    """

    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Cannot chunk empty documentation text.")

    splitter = create_text_splitter(chunk_size, chunk_overlap)
    metadata = {"source": source}

    # Metadata travels with each chunk so the UI can show useful evidence.
    return splitter.create_documents([cleaned_text], metadatas=[metadata])


def validate_chunks(chunks: List[Document]) -> None:
    """Validate that chunking produced searchable document objects.

    Args:
        chunks: Documents returned by the text splitter.

    Raises:
        ValueError: If no chunks were produced or any chunk is blank.
    """

    if not chunks:
        raise ValueError("No chunks were created from the documentation.")

    empty_chunks = [index for index, chunk in enumerate(chunks) if not chunk.page_content.strip()]
    if empty_chunks:
        raise ValueError(f"Chunking produced empty chunks at indexes: {empty_chunks}")
