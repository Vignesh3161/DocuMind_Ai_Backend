import json
import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request, status
from sse_starlette.sse import EventSourceResponse

from documind.api.deps import CurrentUser, DbSession
from documind.core.exceptions import AppError
from documind.core.rate_limit import limiter
from documind.schemas.chat import (
    AskRequest,
    AskResponse,
    ChatSource,
    ConversationCreateRequest,
    ConversationListResponse,
    ConversationRenameRequest,
    ConversationResponse,
    MessageResponse,
    TokenUsage,
)
from documind.services import chat_service, llm_service, rag_service
from documind.services.llm_service import CompletionResult, CompletionUsage, LLMError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def _sse(event: str, data: Any) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, default=str)}


def _source_schema(source: dict[str, Any]) -> ChatSource:
    return ChatSource.model_validate(source)


def _ask_response(result: rag_service.AnswerResult) -> AskResponse:
    return AskResponse(
        conversation_id=result.conversation.id,
        message_id=result.message.id,
        answer=result.message.content,
        sources=[_source_schema(source) for source in result.sources],
        usage=TokenUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        ),
    )


def _refusal_response(context: rag_service.AskContext) -> AskResponse:
    assert context.refusal_message is not None
    return AskResponse(
        conversation_id=context.conversation.id,
        message_id=context.refusal_message.id,
        answer=rag_service.REFUSAL,
        sources=[],
        usage=TokenUsage(prompt_tokens=0, completion_tokens=0),
    )


@router.post("/ask", response_model=AskResponse, summary="Ask a question (non-streaming)")
@limiter.limit("20/minute")
async def ask(
    request: Request,
    payload: AskRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> AskResponse:
    started = time.perf_counter()
    context = await rag_service.begin_ask(
        db,
        current_user,
        conversation_id=payload.conversation_id,
        question=payload.question,
        document_ids=payload.document_ids,
        top_k=payload.top_k,
        hybrid=payload.hybrid,
        rerank=payload.rerank,
    )
    if context.refusal:
        return _refusal_response(context)

    try:
        completion = await llm_service.complete(
            rag_service.build_messages(payload.question, context.hits)
        )
    except LLMError as exc:
        raise AppError(
            str(exc),
            status_code=502,
            code="ai_error",
            details={"conversation_id": str(context.conversation.id)},
        ) from exc
    result = await rag_service.finish_answer(
        db,
        context,
        completion=completion,
        latency_ms=rag_service.elapsed_ms(started),
    )
    return _ask_response(result)


@router.post("/ask/stream", summary="Ask a question (SSE streaming)")
@limiter.limit("20/minute")
async def ask_stream(
    request: Request,
    payload: AskRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> EventSourceResponse:
    async def events() -> AsyncIterator[dict[str, str]]:
        started = time.perf_counter()
        try:
            context = await rag_service.begin_ask(
                db,
                current_user,
                conversation_id=payload.conversation_id,
                question=payload.question,
                document_ids=payload.document_ids,
                top_k=payload.top_k,
                hybrid=payload.hybrid,
                rerank=payload.rerank,
            )
        except AppError as exc:
            yield _sse("error", {"code": exc.code, "message": exc.message})
            return
        except Exception:
            logger.exception("chat stream setup failed")
            yield _sse("error", {"code": "internal_error", "message": "Something went wrong"})
            return

        if context.refusal:
            assert context.refusal_message is not None
            yield _sse("sources", [])
            yield _sse("token", {"delta": rag_service.REFUSAL})
            yield _sse(
                "done",
                {
                    "conversation_id": str(context.conversation.id),
                    "message_id": str(context.refusal_message.id),
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                },
            )
            return

        yield _sse("sources", rag_service.source_payload(context.hits))

        parts: list[str] = []
        usage = CompletionUsage(prompt_tokens=0, completion_tokens=0)
        try:
            async for chunk in llm_service.stream_completion(
                rag_service.build_messages(payload.question, context.hits)
            ):
                if chunk.delta:
                    parts.append(chunk.delta)
                    yield _sse("token", {"delta": chunk.delta})
                if chunk.usage is not None:
                    usage = chunk.usage

            answer = "".join(parts).strip()
            if not answer:
                raise LLMError("The answer could not be generated. Please try again.")

            result = await rag_service.finish_answer(
                db,
                context,
                completion=CompletionResult(
                    content=answer,
                    model=llm_service.active_chat_model(),
                    prompt_tokens=usage.prompt_tokens,
                    completion_tokens=usage.completion_tokens,
                ),
                latency_ms=rag_service.elapsed_ms(started),
            )
        except LLMError as exc:
            yield _sse(
                "error",
                {
                    "code": "ai_error",
                    "message": str(exc),
                    "conversation_id": str(context.conversation.id),
                },
            )
            return
        except Exception:
            logger.exception("chat stream failed")
            yield _sse(
                "error",
                {
                    "code": "internal_error",
                    "message": "Something went wrong",
                    "conversation_id": str(context.conversation.id),
                },
            )
            return

        yield _sse(
            "done",
            {
                "conversation_id": str(result.conversation.id),
                "message_id": str(result.message.id),
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                },
            },
        )

    return EventSourceResponse(events(), headers=SSE_HEADERS, ping=15)


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List conversations",
)
async def list_conversations(
    current_user: CurrentUser,
    db: DbSession,
) -> ConversationListResponse:
    conversations = await chat_service.list_conversations(db, current_user)
    return ConversationListResponse(
        items=[ConversationResponse.model_validate(item) for item in conversations]
    )


@router.post(
    "/conversations",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a conversation",
)
async def create_conversation(
    payload: ConversationCreateRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> ConversationResponse:
    conversation = await chat_service.create_conversation(
        db,
        current_user,
        title=payload.title,
    )
    return ConversationResponse.model_validate(conversation)


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationResponse,
    summary="Rename a conversation",
)
async def rename_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationRenameRequest,
    current_user: CurrentUser,
    db: DbSession,
) -> ConversationResponse:
    conversation = await chat_service.rename_conversation(
        db,
        current_user,
        conversation_id,
        payload.title,
    )
    return ConversationResponse.model_validate(conversation)


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a conversation",
)
async def delete_conversation(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> None:
    await chat_service.delete_conversation(db, current_user, conversation_id)


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageResponse],
    summary="Conversation history",
)
async def list_messages(
    conversation_id: uuid.UUID,
    current_user: CurrentUser,
    db: DbSession,
) -> list[MessageResponse]:
    messages = await chat_service.list_messages(db, current_user, conversation_id)
    return [
        MessageResponse(
            id=message.id,
            role=message.role,
            content=message.content,
            sources=[_source_schema(source) for source in message.sources],
            token_usage=TokenUsage.model_validate(message.token_usage)
            if message.token_usage
            else None,
            latency_ms=message.latency_ms,
            created_at=message.created_at,
        )
        for message in messages
    ]
