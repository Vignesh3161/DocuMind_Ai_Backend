import uuid

from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.db.models.document_chunk import DocumentChunk
from tests.conftest import FakeStorage
from tests.factories import make_pdf

REGISTER_PAYLOAD = {
    "name": "Usage User",
    "email": "usage@example.com",
    "password": "supersecret",
}


async def _auth(client: AsyncClient) -> str:
    response = await client.post("/api/auth/register", json=REGISTER_PAYLOAD)
    assert response.status_code == 201
    return str(response.json()["access_token"])


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _upload(client: AsyncClient, token: str) -> dict:
    response = await client.post(
        "/api/documents",
        headers=_headers(token),
        files={"file": ("policy.pdf", make_pdf(label="usage policy"), "application/pdf")},
    )
    assert response.status_code == 202
    return response.json()


async def _first_chunk_text(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: str,
) -> str:
    async with session_factory() as session:
        chunk = await session.scalar(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == uuid.UUID(document_id))
            .order_by(DocumentChunk.chunk_index)
        )
    assert chunk is not None
    return chunk.content


async def test_usage_summary_aggregates_embeddings_and_completions(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    document = await _upload(client, token)
    question = await _first_chunk_text(session_factory, document["id"])

    ask = await client.post(
        "/api/chat/ask",
        headers=_headers(token),
        json={"question": question},
    )
    assert ask.status_code == 200

    response = await client.get(
        "/api/usage/summary?days=7&tz_offset_minutes=330",
        headers=_headers(token),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["documents"] == 1
    assert body["ready_documents"] == 1
    assert body["conversations"] == 1
    assert body["avg_latency_ms"] is None or body["avg_latency_ms"] >= 0
    assert body["totals"]["events"] >= 2
    assert body["totals"]["prompt_tokens"] > 0
    assert body["totals"]["cost_usd"] >= 0
    assert len(body["daily"]) == 7
    assert sum(day["events"] for day in body["daily"]) == body["totals"]["events"]
    assert sum(day["prompt_tokens"] for day in body["daily"]) == body["totals"]["prompt_tokens"]
    assert (
        sum(entry["events"] for entry in body["by_kind_model"])
        == body["totals"]["events"]
    )
    kinds = {entry["kind"] for entry in body["by_kind_model"]}
    assert {"EMBEDDING", "COMPLETION"} <= kinds


async def test_usage_summary_requires_authentication(client: AsyncClient) -> None:
    response = await client.get("/api/usage/summary")

    assert response.status_code == 401
