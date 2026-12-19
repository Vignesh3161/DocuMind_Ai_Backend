from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from documind.services import embedding_service
from documind.services.embedding_service import EmbeddingError


class FakeEmbeddings:
    def __init__(self, dimensions: int = 1536) -> None:
        self.calls: list[list[str]] = []
        self.dimensions = dimensions
        self.failures = 0

    async def create(
        self,
        *,
        model: str,
        input: list[str],
        dimensions: int,
        encoding_format: str,
    ) -> Any:
        self.calls.append(list(input))
        if self.failures:
            self.failures -= 1
            raise RuntimeError("transient failure")

        data = [
            SimpleNamespace(
                index=index,
                embedding=[
                    round((sum(ord(char) for char in text) % 997) / 1000, 6),
                    *([0.0] * (self.dimensions - 1)),
                ],
            )
            for index, text in enumerate(input)
        ]
        usage = SimpleNamespace(total_tokens=sum(len(text.split()) for text in input))
        return SimpleNamespace(data=data, usage=usage, model=model)


class FakeClient:
    def __init__(self, dimensions: int = 1536) -> None:
        self.embeddings = FakeEmbeddings(dimensions=dimensions)


async def test_embed_texts_returns_empty_without_calling_provider() -> None:
    client = FakeClient()

    result = await embedding_service.embed_texts([], client=client)

    assert result.vectors == []
    assert result.prompt_tokens == 0
    assert client.embeddings.calls == []


async def test_embed_texts_batches_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedding_service.settings, "embedding_batch_size", 2)
    client = FakeClient()
    texts = [f"document sentence {index}" for index in range(5)]

    result = await embedding_service.embed_texts(texts, client=client)

    assert [len(call) for call in client.embeddings.calls] == [2, 2, 1]
    assert len(result.vectors) == len(texts)
    assert all(len(vector) == 1536 for vector in result.vectors)
    for text, vector in zip(texts, result.vectors, strict=True):
        assert vector[0] == round((sum(ord(char) for char in text) % 997) / 1000, 6)
    assert result.prompt_tokens > 0
    assert result.model == embedding_service.settings.embedding_model


async def test_embed_texts_rejects_wrong_dimensions() -> None:
    client = FakeClient(dimensions=10)

    with pytest.raises(EmbeddingError, match="1536-dimensional"):
        await embedding_service.embed_texts(["hello"], client=client)


async def test_embed_texts_retries_transient_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedding_service, "_is_retryable", lambda exc: True)
    monkeypatch.setattr(embedding_service.settings, "embedding_max_retries", 3)
    client = FakeClient()
    client.embeddings.failures = 1

    result = await embedding_service.embed_texts(["retry me"], client=client)

    assert len(result.vectors) == 1
    assert len(client.embeddings.calls) == 2


async def test_embed_texts_wraps_non_retryable_failures() -> None:
    client = FakeClient()
    client.embeddings.failures = 1

    with pytest.raises(EmbeddingError, match="Embedding generation failed"):
        await embedding_service.embed_texts(["fail once"], client=client)


def test_estimate_cost_usd_uses_configured_price() -> None:
    assert embedding_service.estimate_cost_usd(1_000_000) == Decimal("0.020000")
    assert embedding_service.estimate_cost_usd(0) == Decimal("0.000000")
    assert embedding_service.estimate_cost_usd(500_000) == Decimal("0.010000")
    assert embedding_service.estimate_cost_usd(
        1_000_000,
        model="gemini-embedding-001",
    ) == Decimal("0.150000")


class FakeGeminiModels:
    def __init__(self, dimensions: int = 1536, *, include_usage: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.dimensions = dimensions
        self.include_usage = include_usage
        self.failures = 0

    async def embed_content(
        self,
        *,
        model: str,
        contents: list[str],
        config: Any,
    ) -> Any:
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self.failures:
            self.failures -= 1
            raise RuntimeError("transient gemini failure")

        embeddings = [
            SimpleNamespace(
                values=[
                    3.0,
                    4.0,
                    *([0.0] * max(0, self.dimensions - 2)),
                ][: self.dimensions]
            )
            for _ in contents
        ]
        usage = (
            SimpleNamespace(prompt_token_count=len(contents) * 5)
            if self.include_usage
            else None
        )
        return SimpleNamespace(embeddings=embeddings, usage_metadata=usage)


class FakeGeminiClient:
    def __init__(self, dimensions: int = 1536, *, include_usage: bool = False) -> None:
        models = FakeGeminiModels(dimensions=dimensions, include_usage=include_usage)
        self.models = models
        self.aio = SimpleNamespace(models=models)


async def test_gemini_embed_texts_normalizes_and_counts_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedding_service.settings, "embedding_batch_size", 2)
    client = FakeGeminiClient(include_usage=False)
    texts = ["first chunk", "second chunk", "third chunk"]

    result = await embedding_service.embed_texts(
        texts,
        client=client,
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert [len(call["contents"]) for call in client.models.calls] == [2, 1]
    assert client.models.calls[0]["config"].output_dimensionality == 1536
    assert client.models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert len(result.vectors) == 3
    # [3.0, 4.0, 0...] normalized -> [0.6, 0.8, 0...]
    assert result.vectors[0][0] == pytest.approx(0.6)
    assert result.vectors[0][1] == pytest.approx(0.8)
    assert result.prompt_tokens > 0
    assert result.model == embedding_service.settings.gemini_embedding_model


async def test_gemini_embed_texts_prefers_reported_usage_metadata() -> None:
    client = FakeGeminiClient(include_usage=True)

    result = await embedding_service.embed_texts(["alpha", "beta"], client=client)

    assert result.prompt_tokens == 10


async def test_gemini_embed_texts_rejects_wrong_dimensions() -> None:
    client = FakeGeminiClient(dimensions=128)

    with pytest.raises(EmbeddingError, match="1536-dimensional"):
        await embedding_service.embed_texts(["hello"], client=client)


async def test_gemini_embed_texts_requires_api_key_when_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embedding_service.settings, "ai_provider", "gemini")
    monkeypatch.setattr(embedding_service.settings, "gemini_api_key", "")

    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        await embedding_service.embed_texts(["hello"])
