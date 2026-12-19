"""OpenAI and Gemini embeddings with batching, retries, concurrency limits and token accounting."""

import asyncio
import logging
import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from google.genai import types as genai_types

from documind.core.config import get_settings
from documind.services.ai_retry import build_retryer, is_retryable_ai_error
from documind.services.chunk_service import count_tokens
from documind.services.gemini_client import get_client as get_gemini_client
from documind.services.openai_client import get_client as get_openai_client

logger = logging.getLogger(__name__)
settings = get_settings()

_GEMINI_MAX_BATCH_SIZE = 100
_GEMINI_FULL_DIMENSIONS = 3072


class EmbeddingError(Exception):
    """Embedding generation failed in a way the caller should surface."""


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    vectors: list[list[float]]
    prompt_tokens: int
    model: str


def _is_retryable(exc: BaseException) -> bool:
    return is_retryable_ai_error(exc)


def _normalize_l2(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def _resolve_provider_and_client(client: Any | None) -> tuple[Literal["openai", "gemini"], Any]:
    if client is not None:
        if hasattr(client, "embeddings"):
            return "openai", client
        return "gemini", client

    provider = settings.resolved_ai_provider
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise EmbeddingError(
                "GEMINI_API_KEY is not configured, so documents cannot be embedded yet"
            )
        return "gemini", get_gemini_client()

    if not settings.openai_api_key:
        raise EmbeddingError(
            "OPENAI_API_KEY is not configured, so documents cannot be embedded yet"
        )
    return "openai", get_openai_client()


async def _create_openai(client: Any, batch: list[str]) -> Any:
    async def call() -> Any:
        return await client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
            dimensions=settings.embedding_dimensions,
            encoding_format="float",
        )

    retryer = build_retryer(settings.embedding_max_retries, lambda exc: _is_retryable(exc))
    return await retryer(call)


async def _create_gemini(
    client: Any,
    batch: list[str],
    *,
    model: str,
    task_type: str | None,
) -> Any:
    config_kwargs: dict[str, Any] = {
        "output_dimensionality": settings.embedding_dimensions,
    }
    if task_type and model == "gemini-embedding-001":
        config_kwargs["task_type"] = task_type

    async def call() -> Any:
        models_api = client.aio.models if hasattr(client, "aio") else client.models
        return await models_api.embed_content(
            model=model,
            contents=batch,
            config=genai_types.EmbedContentConfig(**config_kwargs),
        )

    retryer = build_retryer(settings.embedding_max_retries, lambda exc: _is_retryable(exc))
    return await retryer(call)


def _validate_vectors(vectors: list[list[float]], expected_count: int) -> None:
    if len(vectors) != expected_count:
        raise EmbeddingError("The embedding provider returned the wrong number of vectors")
    if any(len(vector) != settings.embedding_dimensions for vector in vectors):
        raise EmbeddingError(
            f"The embedding provider returned vectors that are not "
            f"{settings.embedding_dimensions}-dimensional"
        )


def _gemini_tokens(response: Any, batch: list[str]) -> int:
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        reported = int(
            getattr(usage, "prompt_token_count", 0)
            or getattr(usage, "total_token_count", 0)
            or 0
        )
        if reported > 0:
            return reported
    return sum(max(1, count_tokens(text)) for text in batch)


async def _embed_batch_openai(client: Any, batch: list[str]) -> tuple[list[list[float]], int]:
    try:
        response = await _create_openai(client, batch)
    except Exception as exc:
        logger.warning("embedding request failed", exc_info=exc)
        raise EmbeddingError(
            "Embedding generation failed. Please try again in a moment."
        ) from exc

    data = sorted(response.data, key=lambda item: item.index)
    vectors = [list(item.embedding) for item in data]
    _validate_vectors(vectors, len(batch))

    usage = getattr(response, "usage", None)
    tokens = int(getattr(usage, "total_tokens", 0) or getattr(usage, "prompt_tokens", 0) or 0)
    return vectors, tokens


async def _embed_batch_gemini(
    client: Any,
    batch: list[str],
    *,
    model: str,
    task_type: str | None,
) -> tuple[list[list[float]], int]:
    try:
        response = await _create_gemini(client, batch, model=model, task_type=task_type)
    except Exception as exc:
        logger.warning("gemini embedding request failed", exc_info=exc)
        raise EmbeddingError(
            "Embedding generation failed. Please try again in a moment."
        ) from exc

    embeddings = getattr(response, "embeddings", None) or []
    vectors = [list(getattr(item, "values", None) or []) for item in embeddings]
    _validate_vectors(vectors, len(batch))

    if settings.embedding_dimensions != _GEMINI_FULL_DIMENSIONS:
        vectors = [_normalize_l2(vector) for vector in vectors]

    return vectors, _gemini_tokens(response, batch)


async def embed_texts(
    texts: list[str],
    *,
    client: Any | None = None,
    task_type: str | None = None,
) -> EmbeddingResult:
    """Embed texts in batches, preserving input order."""
    provider, resolved_client = _resolve_provider_and_client(client)
    model = settings.gemini_embedding_model if provider == "gemini" else settings.embedding_model

    if not texts:
        return EmbeddingResult(
            vectors=[],
            prompt_tokens=0,
            model=model,
        )

    size = (
        min(settings.embedding_batch_size, _GEMINI_MAX_BATCH_SIZE)
        if provider == "gemini"
        else settings.embedding_batch_size
    )
    batches = [texts[index : index + size] for index in range(0, len(texts), size)]
    semaphore = asyncio.Semaphore(settings.embedding_max_concurrency)

    async def run(batch: list[str]) -> tuple[list[list[float]], int]:
        async with semaphore:
            if provider == "gemini":
                return await _embed_batch_gemini(
                    resolved_client,
                    batch,
                    model=model,
                    task_type=task_type,
                )
            return await _embed_batch_openai(resolved_client, batch)

    results = await asyncio.gather(*(run(batch) for batch in batches))

    vectors: list[list[float]] = []
    tokens = 0
    for batch_vectors, batch_tokens in results:
        vectors.extend(batch_vectors)
        tokens += batch_tokens

    return EmbeddingResult(
        vectors=vectors,
        prompt_tokens=tokens,
        model=model,
    )


def _is_gemini_embedding_model(model: str | None) -> bool:
    if not model:
        return False
    return model == settings.gemini_embedding_model or model.startswith("gemini-")


def estimate_cost_usd(tokens: int, *, model: str | None = None) -> Decimal:
    """Cost for embedding tokens using the configured per-million price."""
    price_value = (
        settings.gemini_embedding_price_per_million_tokens
        if _is_gemini_embedding_model(model)
        else settings.embedding_price_per_million_tokens
    )
    price = Decimal(str(price_value))
    cost = (Decimal(tokens) * price / Decimal(1_000_000)).quantize(Decimal("0.000001"))
    return cost
