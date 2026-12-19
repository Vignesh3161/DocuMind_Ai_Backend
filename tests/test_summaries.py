import uuid

from httpx import AsyncClient

from tests.conftest import FakeChat, FakeStorage
from tests.factories import make_pdf

REGISTER_PAYLOAD = {
    "name": "Summary User",
    "email": "summary@example.com",
    "password": "supersecret",
}


async def _auth(client: AsyncClient, email: str = "summary@example.com") -> str:
    response = await client.post(
        "/api/auth/register",
        json={**REGISTER_PAYLOAD, "email": email},
    )
    assert response.status_code == 201
    return str(response.json()["access_token"])


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _upload(client: AsyncClient, token: str, label: str = "policy") -> dict:
    response = await client.post(
        "/api/documents",
        headers=_headers(token),
        files={"file": ("policy.pdf", make_pdf(label=label), "application/pdf")},
    )
    assert response.status_code == 202
    return response.json()


async def test_summary_is_generated_and_persisted(
    client: AsyncClient,
    fake_storage: FakeStorage,
    fake_chat: FakeChat,
) -> None:
    token = await _auth(client)
    document = await _upload(client, token, label="leave policy")
    fake_chat.answer = "Employees receive 20 days of annual leave."

    response = await client.post(
        f"/api/documents/{document['id']}/summary",
        headers=_headers(token),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["summary"] == "Employees receive 20 days of annual leave."
    assert fake_chat.complete_calls

    detail = await client.get(
        f"/api/documents/{document['id']}",
        headers=_headers(token),
    )
    assert detail.json()["summary"] == body["summary"]


async def test_summary_requires_a_completed_document(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory,
) -> None:
    token = await _auth(client, email="summary-not-ready@example.com")
    document = await _upload(client, token, label="pending")

    async with session_factory() as session:
        from documind.db.models.document import Document, DocumentStatus

        row = await session.get(Document, uuid.UUID(document["id"]))
        assert row is not None
        row.status = DocumentStatus.FAILED
        await session.commit()

    response = await client.post(
        f"/api/documents/{document['id']}/summary",
        headers=_headers(token),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


async def test_summary_rejects_other_users(
    client: AsyncClient,
    fake_storage: FakeStorage,
) -> None:
    owner = await _auth(client, email="summary-owner@example.com")
    other = await _auth(client, email="summary-other@example.com")
    document = await _upload(client, owner, label="private")

    response = await client.post(
        f"/api/documents/{document['id']}/summary",
        headers=_headers(other),
    )

    assert response.status_code == 404
