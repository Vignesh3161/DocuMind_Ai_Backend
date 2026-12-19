import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from documind.db.models.conversation import MessageRole


class AskRequest(BaseModel):
    conversation_id: uuid.UUID | None = None
    question: str = Field(min_length=1, max_length=2_000)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=50)
    top_k: int | None = Field(default=None, ge=1, le=50)
    hybrid: bool | None = None
    rerank: bool | None = None


class TokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class ChatSource(BaseModel):
    citation: int
    document_id: uuid.UUID
    document: str
    page: int
    chunk_id: uuid.UUID
    snippet: str
    score: float


class AskResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: uuid.UUID
    answer: str
    sources: list[ChatSource]
    usage: TokenUsage


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ConversationRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class ConversationResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    items: list[ConversationResponse]


class MessageResponse(BaseModel):
    id: uuid.UUID
    role: MessageRole
    content: str
    sources: list[ChatSource]
    token_usage: TokenUsage | None
    latency_ms: int | None
    created_at: datetime
