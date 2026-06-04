"""Prompt construction helpers for grounded RAG answers.

This module centralises the system prompt, hallucination-guard fallback,
and the OpenAI-compatible message builder so every LLM call uses the
same grounding policy.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from langchain_core.documents import Document


FALLBACK_RESPONSE = (
    "I'm sorry, but the provided documentation does not contain that information."
)

SYSTEM_PROMPT = f"""You are a Senior Upwork API Consultant.

You answer ONLY using the supplied documentation context.

Rules:
- Never use outside knowledge.
- Never guess.
- Never fabricate.
- Never infer undocumented information.

If the answer is unavailable in the context, reply exactly:
"{FALLBACK_RESPONSE}"

Keep responses concise and factual."""


def format_context(documents: Sequence[Document]) -> str:
    """Format retrieved documents into a numbered context block.

    Each chunk is labelled with its source file and character offset so the
    LLM (and later the UI) can trace every claim back to evidence.

    Args:
        documents: Retrieved LangChain Document chunks.

    Returns:
        A readable context string for the LLM prompt, or a notice when
        no relevant documentation was found.
    """

    if not documents:
        return "(No relevant documentation was found for this query.)"

    context_blocks: List[str] = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown source")
        start_index = document.metadata.get("start_index", "unknown")

        # Numbered sources make it easier to compare answer text to evidence.
        context_blocks.append(
            f"Source {index} | {source} | start_index={start_index}\n"
            f"{document.page_content.strip()}"
        )

    return "\n\n---\n\n".join(context_blocks)


def build_messages(
    question: str, documents: Sequence[Document]
) -> List[Dict[str, str]]:
    """Build OpenAI-compatible chat messages for the RAG answer call.

    The system message establishes the grounding policy, and the user
    message combines retrieved context with the developer's question so the
    LLM has everything it needs in a single turn.

    Args:
        question: Developer question entered by the user.
        documents: Top retrieved context chunks.

    Returns:
        A list of role/content dictionaries accepted by OpenAI-compatible APIs.

    Raises:
        ValueError: If the question is blank.
    """

    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    context = format_context(documents)

    # The user message keeps context and task together for API compatibility.
    user_prompt = (
        "Use the context below to answer the developer question.\n\n"
        f"Context:\n{context}\n\n"
        f"Developer question:\n{cleaned_question}"
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
