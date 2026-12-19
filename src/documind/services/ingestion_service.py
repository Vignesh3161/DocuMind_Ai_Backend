"""Shared extraction → chunking → embedding pipeline.

The API used to run this inline; the Celery worker now runs the exact same
pipeline. `run_pipeline_sync` wraps it for the synchronous worker process.
"""

import asyncio
import logging
import threading
from dataclasses import dataclass

from anyio import to_thread

from documind.core.config import get_settings
from documind.services.chunk_service import TextChunk, chunk_pages
from documind.services.embedding_service import EmbeddingError, EmbeddingResult, embed_texts
from documind.services.pdf_service import (
    ExtractionResult,
    PdfProcessingError,
    ScannedPdfError,
    extract_pdf,
    ocr_pdf,
)

logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass(frozen=True, slots=True)
class PipelineResult:
    extraction: ExtractionResult
    chunks: list[TextChunk]
    embedding: EmbeddingResult


# Each prefork worker process keeps one event loop alive for its lifetime. The
# cached AsyncOpenAI client is bound to that loop, so creating a fresh loop per
# task would eventually fail with "event loop is closed".
_worker_loop: asyncio.AbstractEventLoop | None = None
_worker_loop_lock = threading.Lock()


def _extract(data: bytes) -> tuple[ExtractionResult, list[TextChunk]]:
    try:
        result = extract_pdf(data)
    except ScannedPdfError:
        if not settings.ocr_enabled:
            raise
        # No text layer at all: OCR every page.
        result = ocr_pdf(data)
    else:
        if settings.ocr_enabled and result.looks_scanned:
            # Sparse text layer (common for scans with a cover page): OCR only
            # the pages that are missing text, keeping whatever extracted.
            try:
                result = ocr_pdf(data, base=result)
            except PdfProcessingError:
                logger.warning(
                    "OCR was unavailable for a sparse PDF; keeping extracted text",
                    exc_info=True,
                )

    return result, chunk_pages(result.pages)


async def run_pipeline(data: bytes) -> PipelineResult:
    """Extract text, split it into chunks and embed every chunk."""
    extraction, chunks = await to_thread.run_sync(_extract, data)
    if not chunks:
        raise PdfProcessingError("No usable text could be extracted from this PDF")

    embedding = await embed_texts([chunk.content for chunk in chunks])
    if len(embedding.vectors) != len(chunks):
        raise EmbeddingError(
            "The embedding provider returned an unexpected number of vectors."
        )

    return PipelineResult(extraction=extraction, chunks=chunks, embedding=embedding)


def run_pipeline_sync(data: bytes) -> PipelineResult:
    """Blocking entry point used by Celery tasks.

    Reuses one event loop per worker process so the lazily-created AsyncOpenAI
    client is not orphaned between tasks.
    """
    global _worker_loop
    with _worker_loop_lock:
        loop = _worker_loop
        if loop is None or loop.is_closed():
            loop = asyncio.new_event_loop()
            _worker_loop = loop
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(run_pipeline(data))
