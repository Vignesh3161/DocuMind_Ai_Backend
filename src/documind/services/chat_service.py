"""Conversation and message persistence."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from documind.core.exceptions import NotFoundError
from documind.db.models.conversation import Conversation, Message, MessageRole
from documind.db.models.usage_event import UsageEvent
from documind.db.models.user import User

DEFAULT_TITLE = "New conversation"


def title_from_question(question: str) -> str:
    """A short, human-readable title derived from the first question."""
    cleaned = " ".join(question.split())
    if not cleaned:
        return DEFAULT_TITLE
    return cleaned[:80]


async def list_conversations(db: AsyncSession, user: User) -> list[Conversation]:
    return list(
        (
            await db.scalars(
                select(Conversation)
                .where(Conversation.user_id == user.id)
                .order_by(Conversation.updated_at.desc(), Conversation.id)
            )
        ).all()
    )


async def create_conversation(
    db: AsyncSession,
    user: User,
    *,
    title: str | None = None,
    commit: bool = True,
) -> Conversation:
    conversation = Conversation(
        user_id=user.id,
        title=(title or DEFAULT_TITLE).strip() or DEFAULT_TITLE,
    )
    db.add(conversation)
    if commit:
        await db.commit()
        await db.refresh(conversation)
    else:
        await db.flush()
    return conversation


async def get_conversation(
    db: AsyncSession,
    user: User,
    conversation_id: uuid.UUID,
) -> Conversation:
    conversation = await db.scalar(
        select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user.id,
        )
    )
    if conversation is None:
        raise NotFoundError("Conversation not found")
    return conversation


async def rename_conversation(
    db: AsyncSession,
    user: User,
    conversation_id: uuid.UUID,
    title: str,
) -> Conversation:
    conversation = await get_conversation(db, user, conversation_id)
    conversation.title = title.strip() or DEFAULT_TITLE
    conversation.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(conversation)
    return conversation


async def delete_conversation(
    db: AsyncSession,
    user: User,
    conversation_id: uuid.UUID,
) -> None:
    conversation = await get_conversation(db, user, conversation_id)
    message_ids = list(
        (
            await db.scalars(
                select(Message.id).where(Message.conversation_id == conversation.id)
            )
        ).all()
    )
    if message_ids:
        # Explicit updates keep behavior identical on backends without FK enforcement.
        await db.execute(
            update(UsageEvent)
            .where(UsageEvent.message_id.in_(message_ids))
            .values(message_id=None)
        )
        await db.execute(delete(Message).where(Message.id.in_(message_ids)))
    await db.delete(conversation)
    await db.commit()


async def list_messages(
    db: AsyncSession,
    user: User,
    conversation_id: uuid.UUID,
) -> list[Message]:
    await get_conversation(db, user, conversation_id)
    return list(
        (
            await db.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at, Message.id)
            )
        ).all()
    )


async def add_message(
    db: AsyncSession,
    conversation: Conversation,
    *,
    role: MessageRole,
    content: str,
    sources: list[dict[str, Any]] | None = None,
    token_usage: dict[str, int] | None = None,
    latency_ms: int | None = None,
) -> Message:
    message = Message(
        conversation_id=conversation.id,
        role=role,
        content=content,
        sources=sources or [],
        token_usage=token_usage,
        latency_ms=latency_ms,
    )
    db.add(message)
    conversation.updated_at = datetime.now(UTC)
    await db.flush()
    return message
