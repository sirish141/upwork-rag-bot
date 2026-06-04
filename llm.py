"""DeepInfra OpenAI-compatible LLM client."""

from __future__ import annotations

from typing import Dict, List, Optional

import requests

from config import Settings, load_settings


REQUEST_TIMEOUT_SECONDS = 60


def _extract_answer(response_payload: Dict[str, object]) -> str:
    """Extract assistant content from an OpenAI-compatible response payload.

    Args:
        response_payload: JSON response returned by the hosted LLM endpoint.

    Returns:
        Assistant answer text.

    Raises:
        RuntimeError: If the response shape does not contain answer content.
    """

    try:
        choices = response_payload["choices"]
        first_choice = choices[0]  # type: ignore[index]
        message = first_choice["message"]  # type: ignore[index]
        content = message["content"]  # type: ignore[index]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("LLM response did not contain assistant content.") from exc

    answer = str(content).strip()
    if not answer:
        raise RuntimeError("LLM returned an empty answer.")

    # Returning plain text keeps Streamlit rendering and tests straightforward.
    return answer


def call_llm(
    messages: List[Dict[str, str]],
    settings: Optional[Settings] = None,
) -> str:
    """Call the hosted DeepInfra OpenAI-compatible chat completion endpoint.

    Args:
        messages: Chat messages created by the RAG prompt builder.
        settings: Optional settings object, useful for tests.

    Returns:
        The assistant answer text.

    Raises:
        RuntimeError: If credentials are missing or the API call fails.
    """

    active_settings = settings or load_settings(require_api_credentials=True)

    headers = {
        "Authorization": f"Bearer {active_settings.api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": active_settings.model_name,
        "messages": messages,
        "temperature": active_settings.temperature,
    }

    try:
        # requests is used explicitly because it is part of the assignment stack.
        response = requests.post(
            active_settings.api_url,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM API request failed: {exc}") from exc

    try:
        response_payload = response.json()
    except ValueError as exc:
        raise RuntimeError("LLM API returned invalid JSON.") from exc

    return _extract_answer(response_payload)
