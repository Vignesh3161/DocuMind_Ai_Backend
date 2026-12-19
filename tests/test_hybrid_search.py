import uuid

from httpx import AsyncClient

from documind.db.models.document_chunk import DocumentChunk
from documind.services.vector_search_service import (
    _Candidate,
    _fuse_rrf,
    lexical_score,
    rerank_candidates,
)
from tests.conftest import FakeStorage
from tests.factories import make_pdf

REGISTER_PAYLOAD = {
    "name": "Hybrid User",
    "email": "hybrid@example.com",
    "password": "supersecret",
}


def _chunk(content: str, document_id: uuid.UUID | None = None) -> DocumentChunk:
    document_id = document_id or uuid.uuid4()
    return DocumentChunk(
        id=uuid.uuid4(),
        document_id=document_id,
        user_id=uuid.uuid4(),
        chunk_index=0,
        content=content,
        token_count=max(1, len(content) // 4),
        page_start=1,
        page_end=1,
        content_hash=uuid.uuid4().hex,
    )


async def _auth(client: AsyncClient, email: str = "hybrid@example.com") -> str:
    response = await client.post(
        "/api/auth/register",
        json={**REGISTER_PAYLOAD, "email": email},
    )
    assert response.status_code == 201
    return str(response.json()["access_token"])


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _upload(client: AsyncClient, token: str, label: str = "hybrid") -> dict:
    response = await client.post(
        "/api/documents",
        headers=_headers(token),
        files={"file": ("hybrid.pdf", make_pdf(label=label), "application/pdf")},
    )
    assert response.status_code == 202
    return response.json()


def test_lexical_score_rewards_term_coverage() -> None:
    relevant = lexical_score("annual leave policy", "Annual leave policy: 20 days")
    unrelated = lexical_score("annual leave policy", "Server backups run nightly")

    assert relevant > 0.9
    assert unrelated == 0.0


def test_rrf_fusion_prefers_items_in_both_rankings() -> None:
    shared = _chunk("shared")
    vector_only = _chunk("vector")
    lexical_only = _chunk("lexical")

    fused = _fuse_rrf(
        [
            _Candidate(chunk=shared, file_name="a.pdf", score=0.9, vector_score=0.9),
            _Candidate(chunk=vector_only, file_name="a.pdf", score=0.8, vector_score=0.8),
        ],
        [
            _Candidate(chunk=shared, file_name="a.pdf", score=0.7, lexical_score=0.7),
            _Candidate(chunk=lexical_only, file_name="a.pdf", score=0.6, lexical_score=0.6),
        ],
        k=60,
        limit=3,
    )

    assert [candidate.chunk.id for candidate in fused][0] == shared.id
    assert fused[0].score == 1.0
    assert all(0.0 <= candidate.score <= 1.0 for candidate in fused)


def test_reranker_rewards_exact_phrase_and_coverage() -> None:
    exact = _Candidate(
        chunk=_chunk("Annual leave policy grants 20 days"),
        file_name="a.pdf",
        score=0.7,
        vector_score=0.7,
    )
    vague = _Candidate(
        chunk=_chunk("This handbook covers many topics"),
        file_name="b.pdf",
        score=0.7,
        vector_score=0.7,
    )

    ranked = rerank_candidates("annual leave policy", [vague, exact], limit=2)

    assert ranked[0].chunk.id == exact.chunk.id
    assert ranked[0].score > ranked[1].score


async def test_hybrid_search_recalls_lexical_matches_beyond_the_vector_threshold(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client)
    await _upload(client, token, label="policy")

    hybrid = await client.post(
        "/api/search",
        headers=_headers(token),
        json={"query": "policy", "min_similarity": 0.99, "hybrid": True},
    )
    vector_only = await client.post(
        "/api/search",
        headers=_headers(token),
        json={"query": "policy", "min_similarity": 0.99, "hybrid": False},
    )

    assert hybrid.status_code == 200
    assert hybrid.json()["hybrid"] is True
    assert hybrid.json()["results"]
    assert hybrid.json()["results"][0]["lexical_score"] > 0
    assert vector_only.status_code == 200
    assert vector_only.json()["results"] == []


async def test_search_can_disable_reranking(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    token = await _auth(client, email="hybrid-rerank@example.com")
    await _upload(client, token, label="rerank policy")

    response = await client.post(
        "/api/search",
        headers=_headers(token),
        json={"query": "rerank policy", "rerank": False},
    )

    assert response.status_code == 200
    assert response.json()["reranked"] is False
