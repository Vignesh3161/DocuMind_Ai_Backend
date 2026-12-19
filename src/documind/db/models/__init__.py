"""SQLAlchemy models.

Import each new model module here so Alembic autogenerate discovers it.
"""

from documind.db.models.conversation import Conversation, Message, MessageRole
from documind.db.models.document import Document, DocumentStatus
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.refresh_token import RefreshToken
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.db.models.user import User, UserRole

__all__ = [
    "Conversation",
    "Document",
    "DocumentChunk",
    "DocumentStatus",
    "Message",
    "MessageRole",
    "RefreshToken",
    "UsageEvent",
    "UsageKind",
    "User",
    "UserRole",
]
