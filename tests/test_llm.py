from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from documind.services import llm_service
from documind.services.llm_service import LLMError

# Capture real implementations before conftest.py's autouse `fake_chat` patches them.
_REAL_COMPLETE = llm_service.complete
_REAL_STREAM_COMPLETION = llm_service.stream_completion


@pytest.fixture(autouse=True)
def _restore_real_llm(monkeypatch: pytest.MonkeyPatch, fake_chat: Any) -> None:
    monkeypatch.setattr(llm_service, "complete", _REAL_COMPLETE)
    monkeypatch.setattr(llm_service, "stream_completion", _REAL_STREAM_COMPLETION)


class FakeGeminiInteractions:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.response_text = "Leave policy grants 20 days [1]."
        self.input_tokens = 42
        self.output_tokens = 11
        self.failures = 0
        self.stream_error: str | None = None

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.failures:
            self.failures -= 1
            raise RuntimeError("transient gemini error")

        if kwargs.get("stream"):
            async def _events() -> Any:
                yield SimpleNamespace(event_type="interaction.created")
                for part in ["Leave policy ", "grants 20 days [1]."]:
                    yield SimpleNamespace(
                        event_type="step.delta",
                        delta=SimpleNamespace(type="text", text=part),
                    )
                if self.stream_error:
                    yield SimpleNamespace(
                        event_type="error",
                        error=SimpleNamespace(message=self.stream_error),
                    )
                    return
                yield SimpleNamespace(
                    event_type="interaction.completed",
                    interaction=SimpleNamespace(
                        usage=SimpleNamespace(
                            total_input_tokens=self.input_tokens,
                            total_output_tokens=self.output_tokens,
                        )
                    ),
                )

            return _events()

        return SimpleNamespace(
            output_text=self.response_text,
            model=kwargs["model"],
            usage=SimpleNamespace(
                total_input_tokens=self.input_tokens,
                total_output_tokens=self.output_tokens,
            ),
        )


class FakeGeminiClient:
    def __init__(self) -> None:
        self.interactions = FakeGeminiInteractions()
        self.aio = SimpleNamespace(interactions=self.interactions)


async def test_gemini_complete_maps_system_and_user_messages() -> None:
    client = FakeGeminiClient()
    messages = [
        {"role": "system", "content": "Answer only from context."},
        {"role": "user", "content": "What is the policy?"},
    ]

    result = await llm_service.complete(messages, client=client)

    assert result.content == "Leave policy grants 20 days [1]."
    assert result.model == llm_service.settings.gemini_chat_model
    assert result.prompt_tokens == 42
    assert result.completion_tokens == 11

    call = client.interactions.calls[0]
    assert call["system_instruction"] == "Answer only from context."
    assert call["input"] == "What is the policy?"
    assert call["store"] is False
    assert call["stream"] is False
    assert call["generation_config"]["thinking_level"] == llm_service.settings.gemini_thinking_level


async def test_gemini_complete_converts_multiturn_messages() -> None:
    client = FakeGeminiClient()
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Summarize"},
    ]

    await llm_service.complete(messages, client=client)

    steps = client.interactions.calls[0]["input"]
    assert [step["type"] for step in steps] == ["user_input", "model_output", "user_input"]
    assert steps[1]["content"] == [{"type": "text", "text": "Hello"}]


async def test_gemini_complete_rejects_empty_output() -> None:
    client = FakeGeminiClient()
    client.interactions.response_text = "   "

    with pytest.raises(LLMError, match="answer could not be generated"):
        await llm_service.complete([{"role": "user", "content": "hi"}], client=client)


async def test_gemini_complete_retries_transient_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_service, "_is_retryable", lambda exc: True)
    monkeypatch.setattr(llm_service.settings, "chat_max_retries", 2)
    client = FakeGeminiClient()
    client.interactions.failures = 1

    result = await llm_service.complete([{"role": "user", "content": "hi"}], client=client)

    assert result.content == "Leave policy grants 20 days [1]."
    assert len(client.interactions.calls) == 2


async def test_gemini_stream_completion_yields_deltas_and_usage() -> None:
    client = FakeGeminiClient()

    chunks = [
        chunk
        async for chunk in llm_service.stream_completion(
            [{"role": "user", "content": "Stream answer"}],
            client=client,
        )
    ]

    deltas = [chunk.delta for chunk in chunks if chunk.delta]
    usages = [chunk.usage for chunk in chunks if chunk.usage is not None]
    assert "".join(deltas) == "Leave policy grants 20 days [1]."
    assert len(usages) == 1
    assert usages[0].prompt_tokens == 42
    assert usages[0].completion_tokens == 11


async def test_gemini_stream_completion_wraps_stream_error_event() -> None:
    client = FakeGeminiClient()
    client.interactions.stream_error = "deadline exceeded"

    with pytest.raises(LLMError, match="answer could not be generated"):
        async for _chunk in llm_service.stream_completion(
            [{"role": "user", "content": "Stream answer"}],
            client=client,
        ):
            pass


async def test_gemini_complete_requires_api_key_when_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_service.settings, "ai_provider", "gemini")
    monkeypatch.setattr(llm_service.settings, "gemini_api_key", "")

    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        await llm_service.complete([{"role": "user", "content": "hi"}])


def test_estimate_chat_cost_usd_supports_gemini_and_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm_service.settings, "gemini_chat_input_price_per_million_tokens", 1.50)
    monkeypatch.setattr(llm_service.settings, "gemini_chat_output_price_per_million_tokens", 7.50)
    monkeypatch.setattr(llm_service.settings, "chat_input_price_per_million_tokens", 0.15)
    monkeypatch.setattr(llm_service.settings, "chat_output_price_per_million_tokens", 0.60)
    assert llm_service.estimate_chat_cost_usd(
        1_000_000,
        1_000_000,
        model="gemini-4-hydrogen",
    ) == Decimal("9.000000")
    assert llm_service.estimate_chat_cost_usd(
        1_000_000,
        1_000_000,
        model="gpt-4o-mini",
    ) == Decimal("0.750000")
