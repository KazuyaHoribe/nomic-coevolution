"""LLM API adapters for semantic classification.

Provides a unified interface to call different LLM providers for
classifying Nomic rule change proposals. Uses temperature=0 for
deterministic output.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def classify_with_anthropic(
    prompt: str,
    model: str = DEFAULT_ANTHROPIC_MODEL,
    system_prompt: str = "",
) -> str:
    """Call Anthropic API for classification.

    Args:
        prompt: The classification prompt.
        model: Anthropic model ID.
        system_prompt: Optional system prompt.

    Returns:
        Raw text response from the model.
    """
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable is required")

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model,
        max_tokens=512,
        temperature=0,
        system=system_prompt if system_prompt else anthropic.NOT_GIVEN,
        messages=[{"role": "user", "content": prompt}],
    )
    return message.content[0].text


def classify_with_openai(
    prompt: str,
    model: str = DEFAULT_OPENAI_MODEL,
    system_prompt: str = "",
) -> str:
    """Call OpenAI API for classification.

    Args:
        prompt: The classification prompt.
        model: OpenAI model ID.
        system_prompt: Optional system prompt.

    Returns:
        Raw text response from the model.
    """
    import openai

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is required")

    client = openai.OpenAI(api_key=api_key)
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=512,
        temperature=0,
    )
    return response.choices[0].message.content or ""


def classify_text(
    prompt: str,
    provider: str = "anthropic",
    model: str | None = None,
    system_prompt: str = "",
) -> str:
    """Unified classification interface across providers.

    Args:
        prompt: The classification prompt.
        provider: One of "anthropic" or "openai".
        model: Model ID override. Uses provider default if None.
        system_prompt: Optional system prompt.

    Returns:
        Raw text response from the model.

    Raises:
        ValueError: If the provider is not supported.
    """
    if provider == "anthropic":
        return classify_with_anthropic(
            prompt,
            model=model or DEFAULT_ANTHROPIC_MODEL,
            system_prompt=system_prompt,
        )
    if provider == "openai":
        return classify_with_openai(
            prompt,
            model=model or DEFAULT_OPENAI_MODEL,
            system_prompt=system_prompt,
        )
    raise ValueError(f"Unsupported provider: {provider!r}. Use 'anthropic' or 'openai'.")
