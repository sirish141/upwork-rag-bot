"""Ingest the Upwork API PDF into a local ChromaDB vector database."""

from __future__ import annotations

from pathlib import Path
from typing import List

from pypdf import PdfReader

from config import Settings, load_settings
from rag import build_vector_store
from utils.chunking import create_chunks, validate_chunks


PREVIEW_CHARACTERS = 800
MIN_EXTRACTED_CHARACTERS = 500


def load_pdf(document_path: str) -> PdfReader:
    """Load the Upwork API documentation PDF with pypdf.

    Args:
        document_path: Absolute or relative path to the PDF file.

    Returns:
        A PdfReader object for page-level extraction.

    Raises:
        FileNotFoundError: If the PDF path does not exist.
        ValueError: If the path is not a PDF file.
    """

    path = Path(document_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, received: {path}")

    # PdfReader validates the file structure when it opens the document.
    return PdfReader(str(path))


def extract_text(document_path: str) -> str:
    """Extract searchable text from every page of the documentation PDF.

    Args:
        document_path: Path to the Upwork API documentation PDF.

    Returns:
        Combined text extracted from all PDF pages.

    Raises:
        ValueError: If the PDF contains no extractable text.
    """

    reader = load_pdf(document_path)
    extracted_pages: List[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        # Some PDFs contain image-only pages; pypdf returns None for those.
        page_text = page.extract_text() or ""
        if page_text.strip():
            extracted_pages.append(f"\n\n[Page {page_number}]\n{page_text.strip()}")

    combined_text = "\n".join(extracted_pages).strip()
    if not combined_text:
        raise ValueError(
            "No extractable text found. Confirm the PDF is text-based, not scanned."
        )

    return combined_text


def sanity_check(text: str) -> None:
    """Print basic extraction diagnostics to verify the PDF loaded correctly.

    Args:
        text: Extracted documentation text.

    Raises:
        ValueError: If the extracted text is unexpectedly short.
    """

    character_count = len(text)
    if character_count < MIN_EXTRACTED_CHARACTERS:
        raise ValueError(
            "Extracted text is very short. Replace the placeholder with the real API docs PDF."
        )

    # These prints are intentional assignment diagnostics for ingestion review.
    print(f"Total character count: {character_count}")
    print("\nSample text preview:")
    print(text[:PREVIEW_CHARACTERS])


def run_ingestion(settings: Settings) -> None:
    """Run the full PDF extraction, chunking, embedding, and persistence flow.

    Args:
        settings: Runtime settings loaded from environment variables.
    """

    extracted_text = extract_text(settings.document_path)
    sanity_check(extracted_text)

    chunks = create_chunks(
        text=extracted_text,
        source=Path(settings.document_path).name,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    validate_chunks(chunks)

    build_vector_store(chunks, settings)
    print(f"\nCreated {len(chunks)} chunks.")
    print(f"Persisted ChromaDB at: {settings.chroma_db_path}")


def main() -> None:
    """Command-line entry point for ingesting the documentation PDF."""

    settings = load_settings()
    run_ingestion(settings)


if __name__ == "__main__":
    main()
