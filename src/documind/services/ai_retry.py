"""Shared retry classification and tenacity configuration for AI providers."""

from collections.abc import Callable

import httpx
from google.genai import errors as genai_errors
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

_RETRYABLE_CLASS_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
    }
)


def is_retryable_ai_error(exc: BaseException) -> bool:
    """Return True when an upstream OpenAI or Gemini error is safe to retry."""
    if isinstance(
        exc,
        (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True
    if type(exc).__name__ in _RETRYABLE_CLASS_NAMES:
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code >= 500 or exc.status_code == 429
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return isinstance(code, int) and (code >= 500 or code == 429)
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and (status_code >= 500 or status_code == 429)


def build_retryer(
    max_attempts: int,
    predicate: Callable[[BaseException], bool],
) -> AsyncRetrying:
    """Build an exponential-jitter AsyncRetrying helper."""
    return AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential_jitter(initial=0.5, max=8),
        retry=retry_if_exception(predicate),
        reraise=True,
    )
