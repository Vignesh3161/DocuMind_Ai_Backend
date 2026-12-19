import uuid

import numpy as np
import pytest
from httpx import AsyncClient, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent
from documind.services.vector_search_service import _cosine
from tests.conftest import FakeStorage
from tests.factories import make_pdf

REGISTER_PAYLOAD = {
    "name": "Search User",
    "email": "search@example.com",
    "password": "supersecret",
}


async def _auth(client: AsyncClient, email: str = "search@example.com") -> str:
    response = await client.post(
        "/api/auth/register",
        json={**REGISTER_PAYLOAD, "email": email},
    )
    assert response.status_code == 201
    return str(response.json()["access_token"])


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _upload(client: AsyncClient, token: str, data: bytes, filename: str = "doc.pdf") -> dict:
    response = await client.post(
        "/api/documents",
        headers=_headers(token),
        files={"file": (filename, data, "application/pdf")},
    )
    assert response.status_code == 202
    return response.json()


async def _chunks(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: uuid.UUID,
) -> list[DocumentChunk]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_index)
                )
            ).all()
        )


async def _search(
    client: AsyncClient,
    token: str,
    payload: dict,
) -> Response:
    return await client.post(
        "/api/search",
        headers=_headers(token),
        json=payload,
    )


def test_cosine_handles_pgvector_numpy_arrays() -> None:
    left = np.array([1.0, 0.0, 0.0])
    right = np.array([1.0, 0.0, 0.0])

    assert _cosine(left, right) == pytest.approx(1.0)
    assert _cosine(left, np.array([0.0, 1.0, 0.0])) == pytest.approx(0.0)
    assert _cosine(left, np.array([0.0, 0.0, 0.0])) == 0.0


async def test_search_requires_authentication(client: AsyncClient) -> None:
    response = await client.post("/api/search", json={"query": "policy"})

    assert response.status_code == 401


async def test_search_returns_cited_chunks(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    body = await _upload(client, token, make_pdf(pages=2, label="policy"))
    document_id = uuid.UUID(body["id"])
    chunks = await _chunks(session_factory, document_id)

    response = await _search(
        client,
        token,
        {"query": chunks[0].content, "min_similarity": 0.0},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["query"] == chunks[0].content
    assert payload["top_k"] == 8
    assert payload["query_tokens"] > 0
    assert payload["results"]

    top = payload["results"][0]
    assert top["chunk_id"] == str(chunks[0].id)
    assert top["document_id"] == str(document_id)
    assert top["file_name"] == "doc.pdf"
    assert top["page_start"] == chunks[0].page_start
    assert top["page_end"] == chunks[0].page_end
    assert top["content"] == chunks[0].content
    assert top["token_count"] == chunks[0].token_count
    assert top["score"] >= 0.999

    scores = [result["score"] for result in payload["results"]]
    assert scores == sorted(scores, reverse=True)


async def test_search_records_usage_event(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    body = await _upload(client, token, make_pdf(label="usage"))
    document_id = uuid.UUID(body["id"])
    chunks = await _chunks(session_factory, document_id)

    response = await _search(client, token, {"query": chunks[0].content})

    assert response.status_code == 200

    async with session_factory() as session:
        events = list((await session.scalars(select(UsageEvent))).all())

    # One event for embedding the document, one for embedding the query.
    assert len(events) == 2
    document_event = next(
        event for event in events if event.document_id == document_id
    )
    query_event = next(event for event in events if event.document_id is None)
    assert document_event.prompt_tokens > 0
    assert query_event.prompt_tokens > 0


async def test_search_respects_similarity_threshold(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    body = await _upload(client, token, make_pdf(label="threshold"))
    chunks = await _chunks(session_factory, uuid.UUID(body["id"]))

    response = await _search(
        client,
        token,
        {"query": "unrelated zzz gibberish", "min_similarity": 0.99},
    )

    assert response.status_code == 200
    assert response.json()["results"] == []
    assert chunks


async def test_search_is_isolated_per_user(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    first_token = await _auth(client, email="first@example.com")
    second_token = await _auth(client, email="second@example.com")

    first_body = await _upload(client, first_token, make_pdf(label="first"), "first.pdf")
    second_body = await _upload(
        client, second_token, make_pdf(label="second"), "second.pdf"
    )
    first_chunks = await _chunks(session_factory, uuid.UUID(first_body["id"]))
    second_chunks = await _chunks(session_factory, uuid.UUID(second_body["id"]))

    second_response = await _search(
        client,
        second_token,
        {"query": first_chunks[0].content, "min_similarity": 0.0},
    )

    assert second_response.status_code == 200
    document_ids = {result["document_id"] for result in second_response.json()["results"]}
    assert second_body["id"] in document_ids
    assert first_body["id"] not in document_ids
    assert all(
        result["document_id"] != first_body["id"]
        for result in second_response.json()["results"]
    )
    assert second_chunks


async def test_search_rejects_guessed_cross_user_document_ids(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    victim_token = await _auth(client, email="victim@example.com")
    attacker_token = await _auth(client, email="attacker@example.com")
    victim_body = await _upload(
        client, victim_token, make_pdf(label="victim"), "victim.pdf"
    )
    await _upload(client, attacker_token, make_pdf(label="attacker"), "attacker.pdf")

    victim_chunks = await _chunks(session_factory, uuid.UUID(victim_body["id"]))
    response = await _search(
        client,
        attacker_token,
        {
            "query": victim_chunks[0].content,
            "min_similarity": 0.0,
            "document_ids": [victim_body["id"]],
        },
    )

    assert response.status_code == 200
    assert response.json()["results"] == []


async def test_search_filters_by_document_ids(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    first_body = await _upload(client, token, make_pdf(label="alpha"), "alpha.pdf")
    second_body = await _upload(client, token, make_pdf(label="beta"), "beta.pdf")
    first_chunks = await _chunks(session_factory, uuid.UUID(first_body["id"]))

    response = await _search(
        client,
        token,
        {
            "query": first_chunks[0].content,
            "min_similarity": 0.0,
            "document_ids": [second_body["id"]],
        },
    )

    assert response.status_code == 200
    document_ids = {result["document_id"] for result in response.json()["results"]}
    assert document_ids <= {second_body["id"]}
    assert first_body["id"] not in document_ids


async def test_search_honours_top_k(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    body = await _upload(client, token, make_pdf(pages=3, label="many"))
    chunks = await _chunks(session_factory, uuid.UUID(body["id"]))

    response = await _search(
        client,
        token,
        {"query": chunks[0].content, "min_similarity": 0.0, "top_k": 1},
    )

    assert response.status_code == 200
    assert len(response.json()["results"]) == 1
    assert response.json()["results"][0]["chunk_id"] == str(chunks[0].id)


async def test_search_rejects_empty_query(client: AsyncClient) -> None:
    token = await _auth(client)

    response = await _search(client, token, {"query": ""})

    assert response.status_code == 422


async def test_search_supports_mmr(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    body = await _upload(client, token, make_pdf(pages=2, label="diverse"))
    chunks = await _chunks(session_factory, uuid.UUID(body["id"]))

    response = await _search(
        client,
        token,
        {
            "query": chunks[0].content,
            "min_similarity": 0.0,
            "mmr_lambda": 0.7,
            "top_k": 1,
        },
    )

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) <= 1
