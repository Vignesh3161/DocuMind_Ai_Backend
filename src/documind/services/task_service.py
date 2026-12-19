"""Queue documents for background processing."""

import uuid

from anyio import to_thread


def _publish(document_id: str) -> None:
    # Imported lazily so the API can start without a broker connection.
    from documind.workers.document_tasks import process_document_task

    process_document_task.delay(document_id)


async def enqueue_document(document_id: uuid.UUID) -> None:
    """Publish a processing job without blocking the API event loop."""
    await to_thread.run_sync(_publish, str(document_id))
