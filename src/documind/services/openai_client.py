"""Shared lazily-created AsyncOpenAI client."""

from contextlib import suppress
from typing import Any

from openai import AsyncOpenAI

from documind.core.config import get_settings

settings = get_settings()

_client: Any = None


def get_client() -> Any:
    """Return the process-wide AsyncOpenAI client, creating it on first use."""
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


async def aclose() -> None:
    """Close the cached AsyncOpenAI HTTP client on application shutdown."""
    global _client
    client = _client
    _client = None
    if client is None:
        return
    with suppress(Exception):
        await client.close()
