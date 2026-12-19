"""Shared lazily-created Google GenAI client."""

from contextlib import suppress

from google import genai

from documind.core.config import get_settings

settings = get_settings()

_client: genai.Client | None = None
_client_api_key: str | None = None


def get_client() -> genai.Client:
    """Return the process-wide Google GenAI client, creating it on first use."""
    global _client, _client_api_key
    if _client is None or _client_api_key != settings.gemini_api_key:
        _client = genai.Client(api_key=settings.gemini_api_key)
        _client_api_key = settings.gemini_api_key
    return _client


async def aclose() -> None:
    """Close any cached async HTTP pools on application shutdown."""
    global _client, _client_api_key
    client = _client
    _client = None
    _client_api_key = None
    if client is None:
        return
    with suppress(Exception):
        await client.aio.aclose()
    with suppress(Exception):
        client.close()
