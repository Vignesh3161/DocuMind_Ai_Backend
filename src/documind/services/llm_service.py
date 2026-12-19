"""OpenAI and Gemini chat completions with retries, streaming and token accounting."""

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

from documind.core.config import get_settings
from documind.services.ai_retry import build_retryer, is_retryable_ai_error
from documind.services.gemini_client import get_client as get_gemini_client
from documind.services.openai_client import get_client as get_openai_client

logger = logging.getLogger(__name__)
settings = get_settings()


class LLMError(Exception):
    """Chat completion failed in a way the caller should surface."""


@dataclass(frozen=True, slots=True)
class CompletionUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class CompletionResult:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class StreamChunk:
    delta: str
    usage: CompletionUsage | None = None


def _is_retryable(exc: BaseException) -> bool:
    return is_retryable_ai_error(exc)


def active_chat_model() -> str:
    """Return the configured chat model for the active AI provider."""
    return settings.active_chat_model


def _resolve_provider_and_client(client: Any | None) -> tuple[Literal["openai", "gemini"], Any]:
    if client is not None:
        if hasattr(client, "chat"):
            return "openai", client
        return "gemini", client

    provider = settings.resolved_ai_provider
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is not configured, so chat is unavailable")
        return "gemini", get_gemini_client()

    if not settings.openai_api_key:
        raise LLMError("OPENAI_API_KEY is not configured, so chat is unavailable")
    return "openai", get_openai_client()


async def _create_openai(client: Any, messages: list[dict[str, str]], *, stream: bool) -> Any:
    async def call() -> Any:
        return await client.chat.completions.create(
            model=settings.chat_model,
            messages=messages,
            temperature=settings.chat_temperature,
            max_tokens=settings.chat_max_tokens,
            stream=stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
        )

    retryer = build_retryer(settings.chat_max_retries, lambda exc: _is_retryable(exc))
    return await retryer(call)


def _to_gemini_input(messages: list[dict[str, str]]) -> tuple[str | None, Any]:
    system_parts = [
        message["content"]
        for message in messages
        if message.get("role") == "system" and message.get("content")
    ]
    system_instruction = "\n\n".join(system_parts) if system_parts else None

    turns = [message for message in messages if message.get("role") != "system"]
    if len(turns) == 1 and turns[0].get("role") == "user":
        return system_instruction, turns[0].get("content", "")

    steps: list[dict[str, Any]] = []
    for message in turns:
        step_type = "model_output" if message.get("role") == "assistant" else "user_input"
        steps.append(
            {
                "type": step_type,
                "content": [{"type": "text", "text": message.get("content", "")}],
            }
        )
    return system_instruction, steps


def _gemini_generation_config(model: str) -> dict[str, Any]:
    config: dict[str, Any] = {
        "max_output_tokens": settings.gemini_chat_max_tokens,
    }
    if model.startswith(("gemini-4", "gemini-3")):
        config["thinking_level"] = settings.gemini_thinking_level
    return config


async def _create_gemini(client: Any, messages: list[dict[str, str]], *, stream: bool) -> Any:
    model = settings.gemini_chat_model
    system_instruction, interaction_input = _to_gemini_input(messages)
    kwargs: dict[str, Any] = {
        "model": model,
        "input": interaction_input,
        "generation_config": _gemini_generation_config(model),
        "store": False,
        "stream": stream,
    }
    if system_instruction:
        kwargs["system_instruction"] = system_instruction

    async def call() -> Any:
        interactions_api = (
            client.aio.interactions if hasattr(client, "aio") else client.interactions
        )
        return await interactions_api.create(**kwargs)

    retryer = build_retryer(settings.chat_max_retries, lambda exc: _is_retryable(exc))
    return await retryer(call)


async def complete(
    messages: list[dict[str, str]],
    *,
    client: Any | None = None,
) -> CompletionResult:
    """Return a non-streaming chat completion."""
    provider, resolved_client = _resolve_provider_and_client(client)
    try:
        if provider == "gemini":
            response = await _create_gemini(resolved_client, messages, stream=False)
        else:
            response = await _create_openai(resolved_client, messages, stream=False)
    except Exception as exc:
        logger.warning("chat completion failed", exc_info=exc)
        raise LLMError("The answer could not be generated. Please try again.") from exc

    if provider == "gemini":
        content = (getattr(response, "output_text", None) or "").strip()
        if not content:
            raise LLMError("The answer could not be generated. Please try again.")
        usage = getattr(response, "usage", None)
        return CompletionResult(
            content=content,
            model=str(getattr(response, "model", None) or settings.gemini_chat_model),
            prompt_tokens=int(getattr(usage, "total_input_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "total_output_tokens", 0) or 0),
        )

    choices = getattr(response, "choices", None) or []
    content = ""
    if choices:
        message = getattr(choices[0], "message", None)
        content = (getattr(message, "content", None) or "").strip()
    if not content:
        raise LLMError("The answer could not be generated. Please try again.")

    usage = getattr(response, "usage", None)
    return CompletionResult(
        content=content,
        model=str(getattr(response, "model", settings.chat_model)),
        prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
    )


async def stream_completion(
    messages: list[dict[str, str]],
    *,
    client: Any | None = None,
) -> AsyncIterator[StreamChunk]:
    """Yield answer deltas and a final chunk carrying token usage."""
    provider, resolved_client = _resolve_provider_and_client(client)
    try:
        if provider == "gemini":
            stream = await _create_gemini(resolved_client, messages, stream=True)
        else:
            stream = await _create_openai(resolved_client, messages, stream=True)
    except Exception as exc:
        logger.warning("chat stream failed to start", exc_info=exc)
        raise LLMError("The answer could not be generated. Please try again.") from exc

    try:
        if provider == "gemini":
            async for event in stream:
                event_type = getattr(event, "event_type", None)
                if event_type == "step.delta":
                    delta_obj = getattr(event, "delta", None)
                    if getattr(delta_obj, "type", None) == "text":
                        delta = getattr(delta_obj, "text", None) or ""
                        if delta:
                            yield StreamChunk(delta=delta)
                elif event_type == "interaction.completed":
                    interaction = getattr(event, "interaction", None)
                    usage = getattr(interaction, "usage", None)
                    if usage is not None:
                        yield StreamChunk(
                            delta="",
                            usage=CompletionUsage(
                                prompt_tokens=int(
                                    getattr(usage, "total_input_tokens", 0) or 0
                                ),
                                completion_tokens=int(
                                    getattr(usage, "total_output_tokens", 0) or 0
                                ),
                            ),
                        )
                elif event_type == "error":
                    error_obj = getattr(event, "error", None)
                    message = getattr(error_obj, "message", None) or "Gemini stream error"
                    raise RuntimeError(str(message))
            return

        async for event in stream:
            choices = getattr(event, "choices", None) or []
            delta = ""
            if choices:
                choice_delta = getattr(choices[0], "delta", None)
                delta = getattr(choice_delta, "content", None) or ""

            usage = getattr(event, "usage", None)
            parsed_usage = (
                CompletionUsage(
                    prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                )
                if usage is not None
                else None
            )
            if delta or parsed_usage is not None:
                yield StreamChunk(delta=delta, usage=parsed_usage)
    except Exception as exc:
        logger.warning("chat stream failed mid-generation", exc_info=exc)
        raise LLMError("The answer could not be generated. Please try again.") from exc


def _is_gemini_chat_model(model: str | None) -> bool:
    if not model:
        return False
    return model == settings.gemini_chat_model or model.startswith("gemini-")


def estimate_chat_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    model: str | None = None,
) -> Decimal:
    """Cost for a completion using the configured per-million token prices."""
    if _is_gemini_chat_model(model):
        prompt_price = Decimal(str(settings.gemini_chat_input_price_per_million_tokens))
        completion_price = Decimal(str(settings.gemini_chat_output_price_per_million_tokens))
    else:
        prompt_price = Decimal(str(settings.chat_input_price_per_million_tokens))
        completion_price = Decimal(str(settings.chat_output_price_per_million_tokens))
    cost = (
        Decimal(prompt_tokens) * prompt_price
        + Decimal(completion_tokens) * completion_price
    ) / Decimal(1_000_000)
    return cost.quantize(Decimal("0.000001"))
