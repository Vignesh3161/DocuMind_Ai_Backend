"""Inline document processing retained for tests and local fallbacks.

Production uploads are queued to Celery; the worker reuses the same
`ingestion_service.run_pipeline` implementation and persists synchronously.
"""

import logging

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from documind.db.models.document import Document, DocumentStatus
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.services.embedding_service import (
    EmbeddingError,
    EmbeddingResult,
    estimate_cost_usd,
)
from documind.services.ingestion_service import run_pipeline
from documind.services.pdf_service import PdfProcessingError

logger = logging.getLogger(__name__)


async def process_document(
    db: AsyncSession,
    document: Document,
    data: bytes,
    *,
    force: bool = False,
) -> Document:
    """Extract, chunk, embed and persist a document, updating its status."""
    document_id = document.id
    if (
        not force
        and document.status is DocumentStatus.COMPLETED
        and document.total_chunks > 0
    ):
        # Re-processing is safe, but skip the work when nothing changed.
        return document

    document.status = DocumentStatus.PROCESSING
    document.error_message = None
    await db.commit()

    try:
        result = await run_pipeline(data)
    except (PdfProcessingError, EmbeddingError) as exc:
        await _mark_failed(db, document, str(exc))
        return document
    except Exception:
        logger.exception("unexpected error processing document %s", document_id)
        await _mark_failed(
            db,
            document,
            "The document could not be processed. Please try again.",
        )
        return document

    chunks = result.chunks
    embedding = result.embedding

    # Reprocessing must not duplicate chunks.
    try:
        await db.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        db.add_all(
            [
                DocumentChunk(
                    document_id=document_id,
                    user_id=document.user_id,
                    chunk_index=index,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    content_hash=chunk.content_hash,
                    embedding_model=embedding.model,
                    embedding=embedding.vectors[index],
                )
                for index, chunk in enumerate(chunks)
            ]
        )
        db.add(_usage_event(document, embedding))

        document.status = DocumentStatus.COMPLETED
        document.error_message = None
        document.total_pages = result.extraction.total_pages
        document.total_chunks = len(chunks)
        document.ocr_applied = result.extraction.ocr_applied
        await db.commit()
    except Exception:
        await db.rollback()
        logger.exception("could not persist chunks for document %s", document_id)
        await _mark_failed(
            db,
            document,
            "The extracted text could not be saved. Please try again.",
        )
        return document

    await db.refresh(document)
    return document


def _usage_event(document: Document, embedding: EmbeddingResult) -> UsageEvent:
    return UsageEvent(
        user_id=document.user_id,
        kind=UsageKind.EMBEDDING,
        model=embedding.model,
        prompt_tokens=embedding.prompt_tokens,
        completion_tokens=0,
        cost_usd=estimate_cost_usd(embedding.prompt_tokens, model=embedding.model),
        document_id=document.id,
    )


async def _mark_failed(db: AsyncSession, document: Document, message: str) -> None:
    document.status = DocumentStatus.FAILED
    document.error_message = message
    document.total_chunks = 0
    document.ocr_applied = False
    await db.commit()
    await db.refresh(document)
