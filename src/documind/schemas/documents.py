import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from documind.db.models.document import DocumentStatus


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    file_name: str
    mime_type: str
    size_bytes: int
    sha256: str
    status: DocumentStatus
    error_message: str | None
    summary: str | None = None
    total_pages: int
    total_chunks: int
    ocr_applied: bool = False
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    page: int
    limit: int
    pages: int


class DownloadUrlResponse(BaseModel):
    url: str
    file_name: str
    expires_in: int
