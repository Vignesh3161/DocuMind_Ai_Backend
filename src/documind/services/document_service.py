"""Document upload, listing, reprocessing and deletion."""

import hashlib
import logging
import re
import uuid
from contextlib import suppress
from pathlib import PurePosixPath

from fastapi import UploadFile
from sqlalchemy import String, case, cast, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from documind.core.audit import audit
from documind.core.config import get_settings
from documind.core.exceptions import (
    BadRequestError,
    ConflictError,
    NotFoundError,
    PayloadTooLargeError,
    QuotaExceededError,
    StorageError,
)
from documind.db.models.document import Document, DocumentStatus
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent
from documind.db.models.user import User
from documind.services import storage_service, task_service
from documind.services.pdf_service import PdfProcessingError, inspect_pdf

logger = logging.getLogger(__name__)
settings = get_settings()

_READ_CHUNK_BYTES = 1024 * 1024
_PDF_MIME_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream"}
_DANGEROUS_PDF_MARKERS = re.compile(
    rb"/(?:JavaScript|JS|Launch|EmbeddedFile|OpenAction|RichMedia)"
    rb"(?=[\s()<>\[\]{}/%]|$)",
    re.IGNORECASE,
)


def _safe_file_name(raw: str | None) -> str:
    # Browsers may send a full path (and Windows clients use backslashes).
    name = PurePosixPath((raw or "").replace("\\", "/")).name.strip()
    if not name:
        raise BadRequestError("A file name is required")
    if not name.lower().endswith(".pdf"):
        raise BadRequestError("Only PDF files are supported")
    return name[:512]


def _validate_content_type(content_type: str | None) -> None:
    mime = (content_type or "").split(";")[0].strip().lower()
    if mime and mime not in _PDF_MIME_TYPES:
        raise BadRequestError("Only PDF files are supported")


async def _read_upload(upload: UploadFile) -> bytes:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0

    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"File exceeds the {settings.max_upload_mb} MB upload limit"
            )
        chunks.append(chunk)

    if total == 0:
        raise BadRequestError("The uploaded file is empty")
    return b"".join(chunks)


def _inspect_pdf(data: bytes) -> int:
    """Validate PDF bytes and return the page count."""
    if not data.startswith(b"%PDF-"):
        raise BadRequestError("File is not a valid PDF")

    try:
        return inspect_pdf(data)
    except PdfProcessingError as exc:
        raise BadRequestError(str(exc)) from exc


def _scan_pdf(data: bytes) -> None:
    """Reject PDFs with active content before they reach storage or a viewer."""
    if not settings.upload_scan_enabled:
        return
    if _DANGEROUS_PDF_MARKERS.search(data):
        raise BadRequestError(
            "This PDF contains active content (scripts, launch actions or "
            "attachments) and was rejected for safety"
        )


async def _preflight_upload(
    db: AsyncSession,
    user: User,
    incoming_bytes: int,
    digest: str,
) -> None:
    """Reject duplicate uploads and quota overflows in a single database query."""
    duplicate_id, count, total_bytes = (
        await db.execute(
            select(
                func.max(
                    case(
                        (Document.sha256 == digest, cast(Document.id, String)),
                        else_=None,
                    )
                ),
                func.count(Document.id),
                func.coalesce(func.sum(Document.size_bytes), 0),
            ).where(Document.user_id == user.id)
        )
    ).one()

    if duplicate_id is not None:
        raise ConflictError(
            "You have already uploaded this document",
            details={"document_id": str(uuid.UUID(str(duplicate_id)))},
        )

    if int(count) >= settings.max_documents_per_user:
        raise QuotaExceededError(
            f"You have reached the {settings.max_documents_per_user}-document limit"
        )

    max_bytes = settings.max_total_upload_mb_per_user * 1024 * 1024
    if int(total_bytes) + incoming_bytes > max_bytes:
        raise QuotaExceededError(
            f"This upload would exceed your {settings.max_total_upload_mb_per_user} MB "
            "storage quota"
        )


async def _enqueue_or_fail(db: AsyncSession, document: Document) -> Document:
    """Publish a processing job, marking the row FAILED if the broker is down."""
    try:
        await task_service.enqueue_document(document.id)
    except Exception:
        logger.exception("could not enqueue document %s", document.id)
        document.status = DocumentStatus.FAILED
        document.error_message = (
            "Background processing is unavailable. Please try again shortly."
        )
        await db.commit()
    # In production this only reloads PENDING, but local/test inline runners may
    # have completed the document while the job was being published.
    await db.refresh(document)
    return document


async def create_document(db: AsyncSession, user: User, upload: UploadFile) -> Document:
    file_name = _safe_file_name(upload.filename)
    _validate_content_type(upload.content_type)

    data = await _read_upload(upload)
    total_pages = _inspect_pdf(data)
    _scan_pdf(data)
    digest = hashlib.sha256(data).hexdigest()

    await _preflight_upload(db, user, len(data), digest)

    document_id = uuid.uuid4()
    storage_key = f"documents/{user.id}/{document_id}.pdf"
    await storage_service.upload_pdf(data, storage_key)

    document = Document(
        id=document_id,
        user_id=user.id,
        file_name=file_name,
        storage_key=storage_key,
        mime_type="application/pdf",
        size_bytes=len(data),
        sha256=digest,
        status=DocumentStatus.PENDING,
        total_pages=total_pages,
    )
    db.add(document)

    try:
        await db.commit()
    except IntegrityError as exc:
        # Lost a race with a concurrent upload of the same file: the unique
        # (user_id, sha256) constraint is the source of truth.
        await db.rollback()
        with suppress(StorageError):
            await storage_service.delete_object(storage_key)
        existing = await db.scalar(
            select(Document).where(Document.user_id == user.id, Document.sha256 == digest)
        )
        if existing is None:
            raise
        raise ConflictError(
            "You have already uploaded this document",
            details={"document_id": str(existing.id)},
        ) from exc

    audit(
        "document.upload",
        user_id=str(user.id),
        document_id=str(document.id),
        size_bytes=len(data),
    )
    return await _enqueue_or_fail(db, document)


async def reprocess_document(
    db: AsyncSession,
    user: User,
    document_id: uuid.UUID,
) -> Document:
    """Reset a document to PENDING and enqueue a fresh processing job."""
    document = await get_document(db, user, document_id)
    if document.status is DocumentStatus.PROCESSING:
        raise ConflictError(
            "This document is already being processed",
            details={"document_id": str(document.id)},
        )

    # The guard makes the read-then-write safe if a worker claims the document
    # between our SELECT and UPDATE.
    reset = (
        update(Document)
        .where(
            Document.id == document.id,
            Document.user_id == user.id,
            Document.status != DocumentStatus.PROCESSING,
        )
        .values(
            status=DocumentStatus.PENDING,
            error_message=None,
            processing_task_id=None,
            processing_started_at=None,
            processing_finished_at=None,
        )
        .returning(Document.id)
    )
    if (await db.execute(reset)).first() is None:
        await db.rollback()
        raise ConflictError(
            "This document is already being processed",
            details={"document_id": str(document.id)},
        )

    await db.commit()
    await db.refresh(document)
    audit(
        "document.reprocess",
        user_id=str(user.id),
        document_id=str(document.id),
    )
    return await _enqueue_or_fail(db, document)


async def list_documents(
    db: AsyncSession,
    user: User,
    *,
    page: int,
    limit: int,
    status: DocumentStatus | None = None,
    query: str | None = None,
) -> tuple[list[Document], int]:
    conditions = [Document.user_id == user.id]
    if status is not None:
        conditions.append(Document.status == status)
    if query:
        conditions.append(Document.file_name.ilike(f"%{query.strip()}%"))

    total = await db.scalar(select(func.count(Document.id)).where(*conditions)) or 0
    items = (
        await db.scalars(
            select(Document)
            .where(*conditions)
            .order_by(Document.created_at.desc(), Document.id)
            .limit(limit)
            .offset((page - 1) * limit)
        )
    ).all()
    return list(items), int(total)


async def get_document(db: AsyncSession, user: User, document_id: uuid.UUID) -> Document:
    document = await db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == user.id,
        )
    )
    if document is None:
        raise NotFoundError("Document not found")
    return document


async def delete_document(db: AsyncSession, user: User, document_id: uuid.UUID) -> None:
    document = await get_document(db, user, document_id)
    # S3 deletes are idempotent; do this first so a storage outage keeps the row.
    await storage_service.delete_object(document.storage_key)
    # Explicit deletes keep behavior identical on backends without FK enforcement.
    await db.execute(
        delete(DocumentChunk).where(DocumentChunk.document_id == document.id)
    )
    await db.execute(
        update(UsageEvent)
        .where(UsageEvent.document_id == document.id)
        .values(document_id=None)
    )
    await db.delete(document)
    await db.commit()
    audit(
        "document.delete",
        user_id=str(user.id),
        document_id=str(document_id),
    )


async def create_download_url(
    db: AsyncSession,
    user: User,
    document_id: uuid.UUID,
) -> tuple[str, Document]:
    document = await get_document(db, user, document_id)
    url = await storage_service.generate_download_url(document.storage_key)
    return url, document
