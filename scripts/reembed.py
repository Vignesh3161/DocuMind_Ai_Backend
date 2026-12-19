"""Re-run extraction, chunking and embedding for stored documents.

Usage:
    .venv/bin/python scripts/reembed.py
    .venv/bin/python scripts/reembed.py --document-id <uuid>
"""

import argparse
import asyncio
import uuid

from anyio import to_thread
from sqlalchemy import select

from documind.db.models.document import Document
from documind.db.session import AsyncSessionLocal
from documind.services import storage_service
from documind.services.processing_service import process_document


async def _reembed(document_id: uuid.UUID | None) -> None:
    async with AsyncSessionLocal() as session:
        query = select(Document).order_by(Document.created_at)
        if document_id is not None:
            query = query.where(Document.id == document_id)
        documents = list((await session.scalars(query)).all())

        if not documents:
            print("No documents matched.")
            return

        for document in documents:
            print(f"Processing {document.file_name} ({document.id})…")
            try:
                data = await to_thread.run_sync(
                    storage_service.download_bytes,
                    document.storage_key,
                )
                processed = await process_document(session, document, data, force=True)
            except Exception as exc:  # noqa: BLE001 - report and continue the batch
                print(f"  failed: {exc}")
                continue
            print(
                f"  {processed.status.value}: "
                f"{processed.total_chunks} chunks, {processed.total_pages} pages"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document-id", type=uuid.UUID, default=None)
    args = parser.parse_args()
    asyncio.run(_reembed(args.document_id))


if __name__ == "__main__":
    main()
