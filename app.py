"""Streamlit interface for the Upwork API technical support RAG bot.

This module provides the user-facing chatbot UI.  It accepts a developer
question, retrieves grounded context from ChromaDB, calls the DeepInfra
LLM, and displays the answer together with source evidence and latency.
"""

from __future__ import annotations

import time
from typing import List

import streamlit as st
from langchain_core.documents import Document

from config import load_settings
from llm import call_llm
from rag import load_vector_store, retrieve_documents
from utils.prompts import FALLBACK_RESPONSE, build_messages


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

def configure_page() -> None:
    """Configure Streamlit page metadata and top-level visual settings."""

    st.set_page_config(
        page_title="Upwork API Support Assistant",
        page_icon="🔍",
        layout="centered",
    )


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def cached_vector_store():
    """Load the Chroma vector store once per Streamlit session.

    Using ``st.cache_resource`` avoids reloading ChromaDB and the
    embedding model on every user question, keeping latency low.

    Returns:
        A cached Chroma vector store used for repeated user questions.
    """

    settings = load_settings()
    return load_vector_store(settings)


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_sources(documents: List[Document]) -> None:
    """Render the retrieved source snippets used for answer generation.

    Each source is displayed inside a Streamlit expander so the interface
    stays clean while still exposing all evidence for reviewer inspection.

    Args:
        documents: Top retrieved chunks returned by semantic search.
    """

    st.subheader("📚 Sources")
    if not documents:
        st.info("No sufficiently relevant source chunks were retrieved.")
        return

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown source")
        start_index = document.metadata.get("start_index", "unknown")

        with st.expander(
            f"Source {index}: {source} | start_index={start_index}",
            expanded=True,
        ):
            st.write(document.page_content)


def render_latency(latency_seconds: float) -> None:
    """Display the LLM API response latency.

    Args:
        latency_seconds: Wall-clock seconds for the DeepInfra API call.
    """

    st.subheader("⏱️ Latency")
    st.write(f"Latency: {latency_seconds:.2f} seconds")


# ---------------------------------------------------------------------------
# Core question-answering flow
# ---------------------------------------------------------------------------

def answer_user_question(question: str) -> None:
    """Run retrieval, call the LLM, and render answer, sources, and latency.

    This function orchestrates the full RAG pipeline for a single user
    turn: retrieve → build prompt → call LLM → display results.

    Args:
        question: Developer question submitted through the Streamlit form.
    """

    settings = load_settings(require_api_credentials=True)
    vector_store = cached_vector_store()

    # --- Retrieval ---
    with st.spinner("Retrieving relevant documentation..."):
        retrieved_documents = retrieve_documents(
            question,
            vector_store=vector_store,
            settings=settings,
        )

    # --- Hallucination guard (retrieval-level) ---
    # If the retriever found no sufficiently relevant chunks, return
    # the fallback immediately without consuming an LLM API call.
    if not retrieved_documents:
        st.markdown("---")
        st.subheader("💬 Answer")
        st.write(FALLBACK_RESPONSE)
        st.markdown("---")
        render_sources(retrieved_documents)
        st.markdown("---")
        render_latency(0.0)
        return

    # --- Prompt construction ---
    messages = build_messages(question, retrieved_documents)

    # --- LLM call with latency measurement ---
    with st.spinner("Generating grounded answer..."):
        start_time = time.time()
        answer = call_llm(messages, settings)
        end_time = time.time()

    latency_seconds = end_time - start_time

    # --- Render results ---
    st.markdown("---")
    st.subheader("💬 Answer")
    st.write(answer)

    st.markdown("---")
    render_sources(retrieved_documents)

    st.markdown("---")
    render_latency(latency_seconds)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Render the Streamlit app and handle form submission."""

    configure_page()

    st.title("🤖 Upwork API Support Assistant")
    st.write(
        "Ask a developer question about the Upwork API documentation. "
        "Answers are generated **only** from retrieved source chunks."
    )

    st.markdown("---")

    with st.form("question_form"):
        question = st.text_area(
            "Question Input",
            placeholder="Example: How long is an OAuth access token valid for?",
            height=120,
        )
        submitted = st.form_submit_button("Ask")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question before submitting.")
            return

        try:
            answer_user_question(question)
        except Exception as exc:  # Streamlit should display actionable errors.
            st.error(str(exc))


if __name__ == "__main__":
    main()
