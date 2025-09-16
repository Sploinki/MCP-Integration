from __future__ import annotations

from typing import Optional

try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore

import os


def get_openai_client():
    """
    Return an OpenAI client if OPENAI_API_KEY is set and package is
    installed; otherwise return None. Safe to call in all envs.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return None
    try:
        return OpenAI(api_key=api_key)  # type: ignore[call-arg]
    except Exception:
        return None


def get_llm_response(
    prompt: str,
    max_tokens: int = 150,
    temperature: float = 0.7,
) -> Optional[str]:
    """
    Return a concise LLM response for small helper prompts.

    Uses 'gpt-4o-mini' by default. Returns None if the client or key is
    unavailable, or if the call fails.

    Args:
        prompt: User prompt text.
        max_tokens: Max tokens in the output.
        temperature: Sampling temperature.

    Returns:
        Response string or None.
    """
    client = get_openai_client()
    if not client:
        return None
    try:
        # Use Chat Completions API for broad compatibility.
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Be concise and helpful."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        msg = resp.choices[0].message
        if msg and msg.content:
            return msg.content.strip()
        return None
    except Exception:
        return None
