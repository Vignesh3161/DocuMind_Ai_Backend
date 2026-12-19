import hashlib
import uuid

import pytest
from httpx import AsyncClient, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.db.models.document import Document, DocumentStatus
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.services import (
    document_service,
    ingestion_service,
    pdf_service,
    processing_service,
    task_service,
)
from documind.services.embedding_service import EmbeddingError
from tests.conftest import FakeStorage
from tests.factories import make_encrypted_pdf, make_pdf, make_scanned_pdf

REGISTER_PAYLOAD = {
    "name": "Doc Owner",
    "email": "owner@example.com",
    "password": "supersecret",
}


async def _auth(client: AsyncClient, email: str = "owner@example.com") -> str:
    response = await client.post(
        "/api/auth/register",
        json={**REGISTER_PAYLOAD, "email": email},
    )
    assert response.status_code == 201
    return str(response.json()["access_token"])


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _upload(
    client: AsyncClient,
    token: str,
    data: bytes,
    *,
    filename: str = "policy.pdf",
    content_type: str = "application/pdf",
) -> Response:
    return await client.post(
        "/api/documents",
        headers=_headers(token),
        files={"file": (filename, data, content_type)},
    )


async def test_upload_requires_authentication(client: AsyncClient) -> None:
    response = await client.post(
        "/api/documents",
        files={"file": ("policy.pdf", make_pdf(), "application/pdf")},
    )

    assert response.status_code == 401


async def test_upload_processes_document(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)
    data = make_pdf(pages=2, label="policy")

    response = await _upload(client, token, data)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "COMPLETED"
    assert body["file_name"] == "policy.pdf"
    assert body["mime_type"] == "application/pdf"
    assert body["size_bytes"] == len(data)
    assert body["sha256"] == hashlib.sha256(data).hexdigest()
    assert body["total_pages"] == 2
    assert body["total_chunks"] >= 1
    assert body["ocr_applied"] is False
    assert body["error_message"] is None
    assert "storage_key" not in body
    assert len(fake_storage.objects) == 1


async def test_upload_rejects_spoofed_pdf(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)

    response = await _upload(client, token, b"this is not a pdf")

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"
    assert fake_storage.objects == {}


async def test_upload_rejects_non_pdf_extension(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)

    response = await _upload(client, token, make_pdf(), filename="notes.txt")

    assert response.status_code == 400


async def test_upload_rejects_non_pdf_content_type(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)

    response = await _upload(client, token, make_pdf(), content_type="text/plain")

    assert response.status_code == 400


async def test_upload_rejects_oversized_file(
    client: AsyncClient,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = await _auth(client)
    monkeypatch.setattr(document_service.settings, "max_upload_mb", 0)

    response = await _upload(client, token, make_pdf())

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_upload_rejects_too_many_pages(
    client: AsyncClient,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = await _auth(client)
    monkeypatch.setattr(document_service.settings, "max_pdf_pages", 1)

    response = await _upload(client, token, make_pdf(pages=2))

    assert response.status_code == 400
    assert "limit" in response.json()["error"]["message"]


async def test_upload_rejects_encrypted_pdf(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)

    response = await _upload(client, token, make_encrypted_pdf())

    assert response.status_code == 400
    assert "Password-protected" in response.json()["error"]["message"]


async def test_upload_marks_scanned_pdf_failed(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)

    response = await _upload(client, token, make_scanned_pdf())

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "FAILED"
    assert "scanned" in body["error_message"].lower()
    assert body["total_chunks"] == 0


async def test_upload_uses_ocr_for_scanned_pdf(
    client: AsyncClient,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pdf_service,
        "_ocr_page_text",
        lambda page: "OCR recovered the annual leave policy text.",
    )
    token = await _auth(client, email="ocr-owner@example.com")

    response = await _upload(client, token, make_scanned_pdf())

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "COMPLETED"
    assert body["ocr_applied"] is True
    assert body["total_chunks"] >= 1
    assert body["error_message"] is None


async def test_upload_persists_chunks(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    response = await _upload(client, token, make_pdf(pages=2, label="policy"))
    body = response.json()
    document_id = uuid.UUID(body["id"])

    async with session_factory() as session:
        chunks = (
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
        ).all()
        usage = (
            await session.scalars(
                select(UsageEvent).where(UsageEvent.document_id == document_id)
            )
        ).all()

    assert len(chunks) == body["total_chunks"]
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.token_count <= 500 for chunk in chunks)
    assert all(chunk.embedding is not None for chunk in chunks)
    assert all(len(chunk.embedding or []) == 1536 for chunk in chunks)
    assert all(chunk.embedding_model == "text-embedding-3-small" for chunk in chunks)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 2
    assert "policy page 1 of 2" in chunks[0].content
    assert "policy page 2 of 2" in chunks[-1].content
    assert all(chunk.user_id is not None for chunk in chunks)

    assert len(usage) == 1
    assert usage[0].kind is UsageKind.EMBEDDING
    assert usage[0].document_id == document_id
    assert usage[0].prompt_tokens > 0
    assert usage[0].cost_usd >= 0
    assert usage[0].completion_tokens == 0


async def test_reprocessing_is_idempotent(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    data = make_pdf(pages=2, label="idempotent")
    body = (await _upload(client, token, data)).json()
    document_id = uuid.UUID(body["id"])

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        await processing_service.process_document(session, document, data, force=True)

        chunk_count = await session.scalar(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document_id
            )
        )
        usage_count = await session.scalar(
            select(func.count(UsageEvent.id)).where(
                UsageEvent.document_id == document_id
            )
        )

    assert chunk_count == body["total_chunks"]
    assert usage_count == 2


async def test_embedding_failure_marks_document_failed(
    client: AsyncClient,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken_embed_texts(texts: list[str]) -> None:
        raise EmbeddingError("OPENAI_API_KEY is not configured")

    monkeypatch.setattr(ingestion_service, "embed_texts", broken_embed_texts)

    token = await _auth(client)
    response = await _upload(client, token, make_pdf(label="needs-embedding"))

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "FAILED"
    assert "OPENAI_API_KEY" in body["error_message"]
    assert body["total_chunks"] == 0


async def test_duplicate_upload_returns_conflict_with_existing_id(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)
    data = make_pdf(label="duplicate")

    first = await _upload(client, token, data)
    assert first.status_code == 202

    second = await _upload(client, token, data, filename="renamed.pdf")

    assert second.status_code == 409
    error = second.json()["error"]
    assert error["code"] == "conflict"
    assert error["details"]["document_id"] == first.json()["id"]
    assert len(fake_storage.objects) == 1


async def test_list_paginates_filters_and_searches(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)
    for filename, label in [
        ("policy.pdf", "policy"),
        ("handbook.pdf", "handbook"),
        ("notes.pdf", "notes"),
    ]:
        uploaded = await _upload(client, token, make_pdf(label=label), filename=filename)
        assert uploaded.status_code == 202

    first_page = await client.get(
        "/api/documents",
        headers=_headers(token),
        params={"page": 1, "limit": 2},
    )
    assert first_page.status_code == 200
    body = first_page.json()
    assert body["total"] == 3
    assert body["pages"] == 2
    assert body["page"] == 1
    assert body["limit"] == 2
    assert len(body["items"]) == 2

    second_page = await client.get(
        "/api/documents",
        headers=_headers(token),
        params={"page": 2, "limit": 2},
    )
    assert len(second_page.json()["items"]) == 1

    pending = await client.get(
        "/api/documents",
        headers=_headers(token),
        params={"status": "PENDING"},
    )
    assert pending.json()["total"] == 0

    completed = await client.get(
        "/api/documents",
        headers=_headers(token),
        params={"status": "COMPLETED"},
    )
    assert completed.json()["total"] == 3

    search = await client.get(
        "/api/documents",
        headers=_headers(token),
        params={"q": "policy"},
    )
    assert search.json()["total"] == 1
    assert search.json()["items"][0]["file_name"] == "policy.pdf"


async def test_documents_are_isolated_per_user(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    owner = await _auth(client, "owner@example.com")
    other = await _auth(client, "other@example.com")

    created = await _upload(client, owner, make_pdf(label="private"))
    assert created.status_code == 202
    document_id = created.json()["id"]

    other_list = await client.get("/api/documents", headers=_headers(other))
    assert other_list.json()["total"] == 0

    assert (
        await client.get(f"/api/documents/{document_id}", headers=_headers(other))
    ).status_code == 404
    assert (
        await client.delete(f"/api/documents/{document_id}", headers=_headers(other))
    ).status_code == 404

    assert (
        await client.get(f"/api/documents/{document_id}", headers=_headers(owner))
    ).status_code == 200


async def test_download_returns_presigned_url(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)
    created = await _upload(client, token, make_pdf(label="download"))
    document_id = created.json()["id"]

    response = await client.get(
        f"/api/documents/{document_id}/download",
        headers=_headers(token),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["file_name"] == "policy.pdf"
    assert body["expires_in"] == document_service.settings.s3_presign_expire_seconds
    assert body["url"].startswith("https://storage.test/documents/")
    assert body["url"].endswith(f"/{document_id}.pdf")


async def test_delete_removes_row_and_stored_object(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    created = await _upload(client, token, make_pdf(label="delete-me"))
    document_id = uuid.UUID(created.json()["id"])
    storage_keys = list(fake_storage.objects)
    assert len(storage_keys) == 1

    async with session_factory() as session:
        chunk_count = await session.scalar(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document_id
            )
        )
        usage_event = await session.scalar(
            select(UsageEvent).where(UsageEvent.document_id == document_id)
        )
    assert chunk_count and chunk_count > 0
    assert usage_event is not None
    usage_event_id = usage_event.id

    response = await client.delete(
        f"/api/documents/{document_id}",
        headers=_headers(token),
    )

    assert response.status_code == 204
    assert fake_storage.objects == {}
    assert fake_storage.deleted == storage_keys

    async with session_factory() as session:
        remaining_chunks = await session.scalar(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document_id
            )
        )
        remaining_usage = await session.get(UsageEvent, usage_event_id)
    assert remaining_chunks == 0
    assert remaining_usage is not None
    assert remaining_usage.document_id is None
    assert (
        await client.get(f"/api/documents/{document_id}", headers=_headers(token))
    ).status_code == 404


async def test_upload_returns_pending_and_enqueues(
    client: AsyncClient,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queued: list[uuid.UUID] = []

    async def record(document_id: uuid.UUID) -> None:
        queued.append(document_id)

    monkeypatch.setattr(task_service, "enqueue_document", record)

    token = await _auth(client)
    response = await _upload(client, token, make_pdf(label="queued"))

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "PENDING"
    assert body["total_chunks"] == 0
    assert queued == [uuid.UUID(body["id"])]


async def test_upload_marks_failed_when_queue_is_unavailable(
    client: AsyncClient,
    fake_storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def unavailable(document_id: uuid.UUID) -> None:
        raise RuntimeError("redis unavailable")

    monkeypatch.setattr(task_service, "enqueue_document", unavailable)

    token = await _auth(client)
    response = await _upload(client, token, make_pdf(label="broker-down"))

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "FAILED"
    assert "Background processing is unavailable" in body["error_message"]


async def test_reprocess_resets_status_and_enqueues(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = await _auth(client)
    uploaded = await _upload(client, token, make_pdf(label="reprocess"))
    body = uploaded.json()
    document_id = uuid.UUID(body["id"])
    assert body["status"] == "COMPLETED"

    queued: list[uuid.UUID] = []

    async def record(queued_id: uuid.UUID) -> None:
        queued.append(queued_id)

    monkeypatch.setattr(task_service, "enqueue_document", record)

    response = await client.post(
        f"/api/documents/{document_id}/reprocess",
        headers=_headers(token),
    )

    assert response.status_code == 202
    reset = response.json()
    assert reset["status"] == "PENDING"
    assert reset["error_message"] is None
    assert queued == [document_id]

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status.value == "PENDING"
        assert document.processing_task_id is None
        assert document.processing_started_at is None


async def test_reprocess_conflicts_while_processing(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    uploaded = await _upload(client, token, make_pdf(label="busy"))
    document_id = uuid.UUID(uploaded.json()["id"])

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.PROCESSING
        await session.commit()

    response = await client.post(
        f"/api/documents/{document_id}/reprocess",
        headers=_headers(token),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


async def test_reprocess_rejects_other_users(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    owner_token = await _auth(client, email="reprocess-owner@example.com")
    other_token = await _auth(client, email="reprocess-other@example.com")
    uploaded = await _upload(client, owner_token, make_pdf(label="private"))

    response = await client.post(
        f"/api/documents/{uploaded.json()['id']}/reprocess",
        headers=_headers(other_token),
    )

    assert response.status_code == 404
