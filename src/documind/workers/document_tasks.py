"""Celery tasks and the synchronous document-processing pipeline.

Idempotency is enforced with an atomic claim:

    UPDATE documents ... WHERE status='PENDING' RETURNING ...

A duplicate message for a document that is already PROCESSING is skipped. The
same task may reclaim its own PROCESSING row after a retry or worker crash; a
different task may reclaim it only once `PROCESSING_STALE_SECONDS` has elapsed.
"""

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import and_, delete, func, or_, update
from sqlalchemy.orm import Session

from documind.core.config import get_settings
from documind.db.models.document import Document, DocumentStatus
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.db.sync_session import SyncSessionLocal
from documind.services import storage_service
from documind.services.embedding_service import (
    EmbeddingError,
    estimate_cost_usd,
)
from documind.services.ingestion_service import PipelineResult, run_pipeline_sync
from documind.services.pdf_service import PdfProcessingError
from documind.workers.celery_app import celery_app

logger = logging.getLogger(__name__)
settings = get_settings()

SessionFactory = Callable[[], Session]
Downloader = Callable[[str], bytes]
Pipeline = Callable[[bytes], PipelineResult]
OutcomeStatus = Literal["completed", "failed", "skipped"]

FAILED_MESSAGE = "Processing failed after several attempts. Please retry."


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    status: OutcomeStatus
    document_id: str
    retryable: bool = False
    message: str | None = None


def _claim(
    session: Session,
    document_id: uuid.UUID,
    task_id: str,
) -> Any:
    """Atomically move a document to PROCESSING, or return None."""
    cutoff = datetime.now(UTC) - timedelta(seconds=settings.processing_stale_seconds)
    statement = (
        update(Document)
        .where(
            Document.id == document_id,
            or_(
                Document.status == DocumentStatus.PENDING,
                and_(
                    Document.status == DocumentStatus.PROCESSING,
                    or_(
                        Document.processing_task_id == task_id,
                        Document.processing_started_at.is_(None),
                        Document.processing_started_at < cutoff,
                    ),
                ),
            ),
        )
        .values(
            status=DocumentStatus.PROCESSING,
            error_message=None,
            processing_task_id=task_id,
            processing_started_at=func.now(),
            processing_attempts=Document.processing_attempts + 1,
        )
        .returning(Document.user_id, Document.storage_key)
    )
    row = session.execute(statement).first()
    session.commit()
    return row


def _persist_success(
    session: Session,
    document_id: uuid.UUID,
    user_id: uuid.UUID,
    result: PipelineResult,
) -> None:
    embedding = result.embedding
    # Reprocessing must not duplicate chunks. Chunks, usage and status commit
    # together so a crash cannot leave a half-updated document.
    session.execute(
        delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
    )
    session.add_all(
        [
            DocumentChunk(
                document_id=document_id,
                user_id=user_id,
                chunk_index=index,
                content=chunk.content,
                token_count=chunk.token_count,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                content_hash=chunk.content_hash,
                embedding_model=embedding.model,
                embedding=embedding.vectors[index],
            )
            for index, chunk in enumerate(result.chunks)
        ]
    )
    session.add(
        UsageEvent(
            user_id=user_id,
            kind=UsageKind.EMBEDDING,
            model=embedding.model,
            prompt_tokens=embedding.prompt_tokens,
            completion_tokens=0,
            cost_usd=estimate_cost_usd(embedding.prompt_tokens, model=embedding.model),
            document_id=document_id,
        )
    )
    session.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(
            status=DocumentStatus.COMPLETED,
            error_message=None,
            total_pages=result.extraction.total_pages,
            total_chunks=len(result.chunks),
            ocr_applied=result.extraction.ocr_applied,
            processing_finished_at=func.now(),
        )
    )
    session.commit()


def _mark_failed(
    session: Session,
    document_id: uuid.UUID,
    message: str,
) -> None:
    session.execute(
        update(Document)
        .where(
            Document.id == document_id,
            Document.status != DocumentStatus.COMPLETED,
        )
        .values(
            status=DocumentStatus.FAILED,
            error_message=message,
            total_chunks=0,
            ocr_applied=False,
            processing_finished_at=func.now(),
        )
    )
    session.commit()


def mark_document_failed(
    document_id: str,
    message: str = FAILED_MESSAGE,
    *,
    session_factory: SessionFactory | None = None,
) -> None:
    """Mark a document FAILED after retries are exhausted."""
    factory = session_factory or SyncSessionLocal
    with factory() as session:
        _mark_failed(session, uuid.UUID(document_id), message)


def process_document_now(
    document_id: str,
    *,
    task_id: str | None = None,
    session_factory: SessionFactory | None = None,
    download: Downloader | None = None,
    pipeline: Pipeline | None = None,
) -> TaskOutcome:
    """Run one attempt of the ingestion pipeline. Never raises for task errors."""
    factory = session_factory or SyncSessionLocal
    downloader = download or storage_service.download_bytes
    runner = pipeline or run_pipeline_sync
    document_uuid = uuid.UUID(document_id)
    claimed_task_id = task_id or uuid.uuid4().hex

    with factory() as session:
        row = _claim(session, document_uuid, claimed_task_id)
        if row is None:
            logger.info("document %s is already claimed or complete", document_id)
            return TaskOutcome(status="skipped", document_id=document_id)

        try:
            data = downloader(row.storage_key)
        except Exception:
            logger.warning("could not download document %s", document_id, exc_info=True)
            return TaskOutcome(
                status="failed",
                document_id=document_id,
                retryable=True,
                message="The stored PDF could not be downloaded.",
            )

        try:
            result = runner(data)
        except (PdfProcessingError, EmbeddingError) as exc:
            logger.warning("document %s failed permanently: %s", document_id, exc)
            _mark_failed(session, document_uuid, str(exc))
            return TaskOutcome(status="failed", document_id=document_id, message=str(exc))
        except Exception as exc:
            logger.exception("document %s failed; a retry may help", document_id)
            session.rollback()
            return TaskOutcome(
                status="failed",
                document_id=document_id,
                retryable=True,
                message=str(exc) or "The document could not be processed.",
            )

        try:
            _persist_success(session, document_uuid, row.user_id, result)
        except Exception:
            logger.exception("could not persist chunks for document %s", document_id)
            session.rollback()
            return TaskOutcome(
                status="failed",
                document_id=document_id,
                retryable=True,
                message="The extracted text could not be saved.",
            )

    return TaskOutcome(status="completed", document_id=document_id)


def _countdown(retries: int) -> int:
    delay = settings.celery_retry_backoff_seconds * (2**retries)
    return int(min(delay, settings.celery_retry_backoff_max_seconds))


@celery_app.task(
    bind=True,
    name="documind.process_document",
    acks_late=True,
    reject_on_worker_lost=True,
    max_retries=settings.celery_task_max_retries,
)
def process_document_task(self: Any, document_id: str) -> dict[str, str]:
    """Download, extract, chunk, embed and persist one uploaded PDF."""
    task_id = str(self.request.id or uuid.uuid4().hex)
    retries = int(self.request.retries)

    try:
        outcome = process_document_now(document_id, task_id=task_id)
    except Exception as exc:
        logger.exception("unhandled error while processing document %s", document_id)
        if retries < settings.celery_task_max_retries:
            raise self.retry(exc=exc, countdown=_countdown(retries)) from exc
        mark_document_failed(document_id)
        raise

    if not outcome.retryable:
        return {"document_id": document_id, "status": outcome.status}

    if retries < settings.celery_task_max_retries:
        raise self.retry(
            exc=RuntimeError(outcome.message or "Document processing failed"),
            countdown=_countdown(retries),
        )

    mark_document_failed(document_id)
    raise RuntimeError(outcome.message or "Document processing failed")
