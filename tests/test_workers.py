import hashlib
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import documind.db.models  # noqa: F401  (register models on Base.metadata)
from documind.core.config import get_settings
from documind.db.base import Base
from documind.db.models.document import Document, DocumentStatus
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.db.models.user import User
from documind.services.chunk_service import TextChunk
from documind.services.embedding_service import EmbeddingResult
from documind.services.ingestion_service import PipelineResult
from documind.services.pdf_service import ExtractedPage, ExtractionResult
from documind.workers import document_tasks
from documind.workers.celery_app import celery_app
from tests.factories import make_pdf, make_scanned_pdf

settings = get_settings()


@pytest.fixture
def sync_session_factory() -> Iterator[sessionmaker[Session]]:
    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    yield factory
    Base.metadata.drop_all(engine)
    engine.dispose()


def _create_document(
    factory: sessionmaker[Session],
    *,
    status: DocumentStatus = DocumentStatus.PENDING,
    task_id: str | None = None,
    started_at: datetime | None = None,
) -> uuid.UUID:
    with factory() as session:
        user = User(
            name="Worker User",
            email=f"{uuid.uuid4()}@example.com",
            password_hash="not-a-real-hash",
        )
        session.add(user)
        session.flush()
        document = Document(
            user_id=user.id,
            file_name="policy.pdf",
            storage_key=f"documents/{user.id}/policy.pdf",
            mime_type="application/pdf",
            size_bytes=10,
            sha256=uuid.uuid4().hex,
            status=status,
            processing_task_id=task_id,
            processing_started_at=started_at,
            processing_attempts=1 if status is DocumentStatus.PROCESSING else 0,
        )
        session.add(document)
        session.commit()
        return document.id


def _fake_result(
    text: str = "Employees get 20 days of leave.",
    *,
    ocr_applied: bool = False,
) -> PipelineResult:
    return PipelineResult(
        extraction=ExtractionResult(
            pages=[ExtractedPage(number=1, text=text)],
            total_chars=len(text),
            looks_scanned=False,
            ocr_applied=ocr_applied,
        ),
        chunks=[
            TextChunk(
                content=text,
                token_count=8,
                page_start=1,
                page_end=1,
                content_hash=hashlib.sha256(text.encode()).hexdigest(),
            )
        ],
        embedding=EmbeddingResult(
            vectors=[[0.1] * 1536],
            prompt_tokens=8,
            model="text-embedding-3-small",
        ),
    )


def test_worker_completes_document_and_records_usage(
    sync_session_factory: sessionmaker[Session],
) -> None:
    document_id = _create_document(sync_session_factory)
    data = make_pdf(pages=2, label="worker")

    outcome = document_tasks.process_document_now(
        str(document_id),
        task_id="task-1",
        session_factory=sync_session_factory,
        download=lambda key: data,
    )

    assert outcome.status == "completed"
    with sync_session_factory() as session:
        document = session.get(Document, document_id)
        assert document is not None
        assert document.status is DocumentStatus.COMPLETED
        assert document.total_pages == 2
        assert document.total_chunks >= 1
        assert document.processing_attempts == 1
        assert document.processing_task_id == "task-1"
        assert document.processing_finished_at is not None
        assert document.error_message is None

        chunks = list(
            session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        )
        usage = list(
            session.scalars(
                select(UsageEvent).where(UsageEvent.document_id == document_id)
            )
        )
    assert len(chunks) == document.total_chunks
    assert len(usage) == 1
    assert usage[0].kind is UsageKind.EMBEDDING
    assert usage[0].prompt_tokens > 0


def test_worker_records_ocr_usage(
    sync_session_factory: sessionmaker[Session],
) -> None:
    document_id = _create_document(sync_session_factory)
    result = _fake_result(ocr_applied=True)

    outcome = document_tasks.process_document_now(
        str(document_id),
        task_id="task-ocr",
        session_factory=sync_session_factory,
        download=lambda key: b"%PDF-1.4",
        pipeline=lambda data: result,
    )

    assert outcome.status == "completed"
    with sync_session_factory() as session:
        document = session.get(Document, document_id)
        assert document is not None
        assert document.ocr_applied is True


def test_duplicate_job_does_not_process_twice(
    sync_session_factory: sessionmaker[Session],
) -> None:
    document_id = _create_document(sync_session_factory)
    data = make_pdf(label="duplicate-worker")

    first = document_tasks.process_document_now(
        str(document_id),
        task_id="task-1",
        session_factory=sync_session_factory,
        download=lambda key: data,
    )
    second = document_tasks.process_document_now(
        str(document_id),
        task_id="task-2",
        session_factory=sync_session_factory,
        download=lambda key: data,
    )

    assert first.status == "completed"
    assert second.status == "skipped"
    with sync_session_factory() as session:
        document = session.get(Document, document_id)
        assert document is not None
        assert document.processing_attempts == 1
        chunk_count = session.scalar(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document_id
            )
        )
        usage_count = session.scalar(
            select(func.count(UsageEvent.id)).where(
                UsageEvent.document_id == document_id
            )
        )
    assert chunk_count == document.total_chunks
    assert usage_count == 1


def test_active_processing_blocks_a_different_task(
    sync_session_factory: sessionmaker[Session],
) -> None:
    document_id = _create_document(
        sync_session_factory,
        status=DocumentStatus.PROCESSING,
        task_id="running-task",
        started_at=datetime.now(UTC),
    )

    outcome = document_tasks.process_document_now(
        str(document_id),
        task_id="other-task",
        session_factory=sync_session_factory,
        download=lambda key: make_pdf(),
    )

    assert outcome.status == "skipped"


def test_same_task_can_reclaim_after_a_crash(
    sync_session_factory: sessionmaker[Session],
) -> None:
    document_id = _create_document(
        sync_session_factory,
        status=DocumentStatus.PROCESSING,
        task_id="crashed-task",
        started_at=datetime.now(UTC),
    )

    outcome = document_tasks.process_document_now(
        str(document_id),
        task_id="crashed-task",
        session_factory=sync_session_factory,
        download=lambda key: make_pdf(label="reclaimed"),
    )

    assert outcome.status == "completed"
    with sync_session_factory() as session:
        document = session.get(Document, document_id)
        assert document is not None
        assert document.status is DocumentStatus.COMPLETED
        assert document.processing_attempts == 2


def test_stale_processing_row_is_reclaimed(
    sync_session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "processing_stale_seconds", 60)
    document_id = _create_document(
        sync_session_factory,
        status=DocumentStatus.PROCESSING,
        task_id="dead-task",
        started_at=datetime.now(UTC) - timedelta(seconds=120),
    )

    outcome = document_tasks.process_document_now(
        str(document_id),
        task_id="fresh-task",
        session_factory=sync_session_factory,
        download=lambda key: make_pdf(label="stale"),
    )

    assert outcome.status == "completed"


def test_scanned_pdf_fails_without_retry(
    sync_session_factory: sessionmaker[Session],
) -> None:
    document_id = _create_document(sync_session_factory)

    outcome = document_tasks.process_document_now(
        str(document_id),
        task_id="task-scan",
        session_factory=sync_session_factory,
        download=lambda key: make_scanned_pdf(),
    )

    assert outcome.status == "failed"
    assert outcome.retryable is False
    with sync_session_factory() as session:
        document = session.get(Document, document_id)
        assert document is not None
        assert document.status is DocumentStatus.FAILED
        assert document.total_chunks == 0
        assert document.error_message is not None
        assert "scanned PDF" in document.error_message


def test_transient_failure_stays_processing_for_retry(
    sync_session_factory: sessionmaker[Session],
) -> None:
    document_id = _create_document(sync_session_factory)

    def boom(data: bytes) -> PipelineResult:
        raise RuntimeError("temporary outage")

    outcome = document_tasks.process_document_now(
        str(document_id),
        task_id="task-retry",
        session_factory=sync_session_factory,
        download=lambda key: b"pdf-bytes",
        pipeline=boom,
    )

    assert outcome.status == "failed"
    assert outcome.retryable is True
    with sync_session_factory() as session:
        document = session.get(Document, document_id)
        assert document is not None
        assert document.status is DocumentStatus.PROCESSING
        assert document.processing_task_id == "task-retry"

    document_tasks.mark_document_failed(
        str(document_id),
        "Processing failed after several attempts. Please retry.",
        session_factory=sync_session_factory,
    )
    with sync_session_factory() as session:
        document = session.get(Document, document_id)
        assert document is not None
        assert document.status is DocumentStatus.FAILED
        assert document.error_message == (
            "Processing failed after several attempts. Please retry."
        )


def test_celery_app_uses_late_acks_and_single_prefetch() -> None:
    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.task_reject_on_worker_lost is True
    assert celery_app.conf.worker_prefetch_multiplier == 1
    assert celery_app.conf.task_default_queue == "documents"


def test_maintenance_task_is_registered_and_scheduled() -> None:
    from documind.workers import maintenance_tasks  # noqa: F401

    assert "documind.purge_refresh_tokens" in celery_app.tasks
    assert celery_app.conf.beat_schedule["purge-expired-refresh-tokens"]["task"] == (
        "documind.purge_refresh_tokens"
    )
