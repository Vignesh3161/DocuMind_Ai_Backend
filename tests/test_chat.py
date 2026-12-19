import json
import uuid
from collections.abc import Iterable

from httpx import AsyncClient, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.db.models.conversation import Conversation, Message, MessageRole
from documind.db.models.document_chunk import DocumentChunk
from documind.db.models.usage_event import UsageEvent, UsageKind
from documind.services import rag_service
from documind.services.llm_service import LLMError
from tests.conftest import FakeChat, FakeStorage
from tests.factories import make_pdf

REGISTER_PAYLOAD = {
    "name": "Chat User",
    "email": "chat@example.com",
    "password": "supersecret",
}


async def _auth(client: AsyncClient, email: str = "chat@example.com") -> str:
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
    *,
    pages: int = 2,
    label: str = "policy",
    filename: str = "policy.pdf",
) -> dict:
    response = await client.post(
        "/api/documents",
        headers=_headers(token),
        files={"file": (filename, make_pdf(pages=pages, label=label), "application/pdf")},
    )
    assert response.status_code == 202
    return response.json()


async def _chunks(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: str,
) -> list[DocumentChunk]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == uuid.UUID(document_id))
                    .order_by(DocumentChunk.chunk_index)
                )
            ).all()
        )


async def _ask(client: AsyncClient, token: str, payload: dict) -> Response:
    return await client.post(
        "/api/chat/ask",
        headers=_headers(token),
        json=payload,
    )


def _parse_sse(lines: Iterable[str]) -> list[tuple[str, object]]:
    events: list[tuple[str, object]] = []
    event: str | None = None
    data: list[str] = []
    for line in lines:
        if line.startswith("event:"):
            event = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data.append(line.removeprefix("data:").strip())
        elif line == "":
            if event is not None and data:
                events.append((event, json.loads("\n".join(data))))
            event = None
            data = []
    return events


async def test_ask_requires_authentication(client: AsyncClient) -> None:
    response = await client.post("/api/chat/ask", json={"question": "hello"})

    assert response.status_code == 401


async def test_ask_creates_conversation_and_cites_sources(
    client: AsyncClient,
    fake_storage: FakeStorage,
    fake_chat: FakeChat,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    document = await _upload(client, token)
    chunks = await _chunks(session_factory, document["id"])
    question = chunks[0].content

    response = await _ask(client, token, {"question": question})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == fake_chat.answer
    assert body["usage"] == {
        "prompt_tokens": fake_chat.prompt_tokens,
        "completion_tokens": fake_chat.completion_tokens,
    }
    assert body["sources"]

    source = body["sources"][0]
    assert source["citation"] == 1
    assert source["document_id"] == document["id"]
    assert source["document"] == "policy.pdf"
    assert source["chunk_id"] == str(chunks[0].id)
    assert source["page"] == chunks[0].page_start
    assert source["snippet"] == chunks[0].content
    assert 0.99 <= source["score"] <= 1.000001

    assert len(fake_chat.complete_calls) == 1
    messages = fake_chat.complete_calls[0]
    assert messages[0]["role"] == "system"
    assert "CONTEXT" in messages[0]["content"]
    assert "<context>" in messages[1]["content"]
    assert question in messages[1]["content"]

    conversation_id = uuid.UUID(body["conversation_id"])
    async with session_factory() as session:
        conversation = await session.get(Conversation, conversation_id)
        assert conversation is not None
        assert conversation.title == " ".join(question.split())[:80]

        stored = list(
            (
                await session.scalars(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.created_at, Message.id)
                )
            ).all()
        )
        assert [message.role for message in stored] == [
            MessageRole.USER,
            MessageRole.ASSISTANT,
        ]
        assert stored[1].content == fake_chat.answer
        assert stored[1].sources[0]["citation"] == 1
        assert stored[1].token_usage == {
            "prompt_tokens": fake_chat.prompt_tokens,
            "completion_tokens": fake_chat.completion_tokens,
        }
        assert stored[1].latency_ms is not None

        usage = list(
            (
                await session.scalars(
                    select(UsageEvent).where(UsageEvent.message_id == stored[1].id)
                )
            ).all()
        )
        assert len(usage) == 1
        assert usage[0].kind is UsageKind.COMPLETION
        assert usage[0].prompt_tokens == fake_chat.prompt_tokens
        assert usage[0].completion_tokens == fake_chat.completion_tokens
        assert usage[0].cost_usd > 0


async def test_ask_refuses_when_nothing_is_retrieved(
    client: AsyncClient,
    fake_chat: FakeChat,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)

    response = await _ask(client, token, {"question": "What is the refund policy?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == rag_service.REFUSAL
    assert body["sources"] == []
    assert body["usage"] == {"prompt_tokens": 0, "completion_tokens": 0}
    assert fake_chat.complete_calls == []

    async with session_factory() as session:
        messages = list((await session.scalars(select(Message))).all())
    assert [message.role for message in messages] == [
        MessageRole.USER,
        MessageRole.ASSISTANT,
    ]
    assert messages[1].content == rag_service.REFUSAL
    assert messages[1].sources == []


async def test_ask_reuses_conversation_and_reloads_history(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    document = await _upload(client, token, label="history")
    chunks = await _chunks(session_factory, document["id"])
    question = chunks[0].content

    first = await _ask(client, token, {"question": question})
    assert first.status_code == 200
    conversation_id = first.json()["conversation_id"]

    second = await _ask(
        client,
        token,
        {"conversation_id": conversation_id, "question": question},
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conversation_id

    history = await client.get(
        f"/api/chat/conversations/{conversation_id}/messages",
        headers=_headers(token),
    )
    assert history.status_code == 200
    messages = history.json()
    assert [message["role"] for message in messages] == [
        "USER",
        "ASSISTANT",
        "USER",
        "ASSISTANT",
    ]
    assert messages[0]["content"] == question
    assert messages[1]["sources"][0]["citation"] == 1
    assert messages[1]["token_usage"]["prompt_tokens"] > 0

    conversations = await client.get(
        "/api/chat/conversations",
        headers=_headers(token),
    )
    assert conversations.status_code == 200
    items = conversations.json()["items"]
    assert len(items) == 1
    assert items[0]["id"] == conversation_id


async def test_conversation_crud_and_ownership(
    client: AsyncClient,
) -> None:
    first_token = await _auth(client, email="first-chat@example.com")
    second_token = await _auth(client, email="second-chat@example.com")

    created = await client.post(
        "/api/chat/conversations",
        headers=_headers(first_token),
        json={"title": "My research"},
    )
    assert created.status_code == 201
    conversation_id = created.json()["id"]
    assert created.json()["title"] == "My research"

    renamed = await client.patch(
        f"/api/chat/conversations/{conversation_id}",
        headers=_headers(first_token),
        json={"title": "Renamed"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed"

    second_list = await client.get(
        "/api/chat/conversations",
        headers=_headers(second_token),
    )
    assert second_list.json()["items"] == []

    forbidden_history = await client.get(
        f"/api/chat/conversations/{conversation_id}/messages",
        headers=_headers(second_token),
    )
    assert forbidden_history.status_code == 404

    deleted = await client.delete(
        f"/api/chat/conversations/{conversation_id}",
        headers=_headers(first_token),
    )
    assert deleted.status_code == 204

    missing = await client.get(
        f"/api/chat/conversations/{conversation_id}/messages",
        headers=_headers(first_token),
    )
    assert missing.status_code == 404


async def test_ask_rejects_cross_user_conversation(
    client: AsyncClient,
) -> None:
    first_token = await _auth(client, email="owner-chat@example.com")
    second_token = await _auth(client, email="intruder-chat@example.com")
    created = await client.post(
        "/api/chat/conversations",
        headers=_headers(first_token),
        json={},
    )
    conversation_id = created.json()["id"]

    response = await _ask(
        client,
        second_token,
        {"conversation_id": conversation_id, "question": "Hello"},
    )

    assert response.status_code == 404


async def test_ask_llm_failure_returns_502(
    client: AsyncClient,
    fake_storage: FakeStorage,
    fake_chat: FakeChat,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    document = await _upload(client, token, label="failure")
    chunks = await _chunks(session_factory, document["id"])
    fake_chat.fail = LLMError("The answer could not be generated.")

    response = await _ask(client, token, {"question": chunks[0].content})

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "ai_error"


async def test_stream_emits_sources_tokens_then_done(
    client: AsyncClient,
    fake_storage: FakeStorage,
    fake_chat: FakeChat,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    document = await _upload(client, token, label="stream")
    chunks = await _chunks(session_factory, document["id"])
    question = chunks[0].content

    async with client.stream(
        "POST",
        "/api/chat/ask/stream",
        headers=_headers(token),
        json={"question": question},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse([line async for line in response.aiter_lines()])

    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert "token" in names
    assert names[-1] == "done"
    assert "error" not in names

    sources = events[0][1]
    assert sources[0]["chunk_id"] == str(chunks[0].id)
    answer = "".join(
        payload["delta"] for name, payload in events if name == "token"
    )
    assert answer == fake_chat.answer

    done = events[-1][1]
    assert done["usage"] == {
        "prompt_tokens": fake_chat.prompt_tokens,
        "completion_tokens": fake_chat.completion_tokens,
    }

    history = await client.get(
        f"/api/chat/conversations/{done['conversation_id']}/messages",
        headers=_headers(token),
    )
    messages = history.json()
    assert messages[-1]["content"] == fake_chat.answer
    assert messages[-1]["sources"][0]["citation"] == 1
    assert messages[-1]["token_usage"] == done["usage"]


async def test_stream_refusal_skips_llm(
    client: AsyncClient,
    fake_chat: FakeChat,
) -> None:
    token = await _auth(client)

    async with client.stream(
        "POST",
        "/api/chat/ask/stream",
        headers=_headers(token),
        json={"question": "Nothing matches this"},
    ) as response:
        assert response.status_code == 200
        events = _parse_sse([line async for line in response.aiter_lines()])

    assert [name for name, _ in events] == ["sources", "token", "done"]
    assert events[0][1] == []
    assert events[1][1]["delta"] == rag_service.REFUSAL
    assert fake_chat.stream_calls == []


async def test_stream_llm_failure_emits_error_event(
    client: AsyncClient,
    fake_storage: FakeStorage,
    fake_chat: FakeChat,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    document = await _upload(client, token, label="stream-error")
    chunks = await _chunks(session_factory, document["id"])
    fake_chat.fail = LLMError("The answer could not be generated.")

    async with client.stream(
        "POST",
        "/api/chat/ask/stream",
        headers=_headers(token),
        json={"question": chunks[0].content},
    ) as response:
        assert response.status_code == 200
        events = _parse_sse([line async for line in response.aiter_lines()])

    assert [name for name, _ in events] == ["sources", "error"]
    error = events[-1][1]
    assert error["code"] == "ai_error"
    assert error["conversation_id"]


async def test_deleting_conversation_nulls_usage_message_reference(
    client: AsyncClient,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    token = await _auth(client)
    document = await _upload(client, token, label="cleanup")
    chunks = await _chunks(session_factory, document["id"])

    answer = await _ask(client, token, {"question": chunks[0].content})
    conversation_id = uuid.UUID(answer.json()["conversation_id"])

    async with session_factory() as session:
        usage = await session.scalar(
            select(UsageEvent).where(UsageEvent.kind == UsageKind.COMPLETION)
        )
        assert usage is not None
        usage_id = usage.id
        assert usage.message_id is not None

    deleted = await client.delete(
        f"/api/chat/conversations/{conversation_id}",
        headers=_headers(token),
    )
    assert deleted.status_code == 204

    async with session_factory() as session:
        stored = await session.get(UsageEvent, usage_id)
        message_count = len(list((await session.scalars(select(Message))).all()))
    assert stored is not None
    assert stored.message_id is None
    assert message_count == 0


def test_cited_sources_filters_uncited_entries() -> None:
    sources = rag_service.source_payload(
        [
            _hit(1, "a.pdf", 1),
            _hit(2, "b.pdf", 4),
            _hit(3, "c.pdf", 9),
        ]
    )

    cited = rag_service.cited_sources("See [1] and [3].", sources)
    assert [source["citation"] for source in cited] == [1, 3]
    assert rag_service.cited_sources("No citations here.", sources) == sources


def test_source_payload_never_invents_metadata() -> None:
    hit = _hit(7, "source.pdf", 3)

    payload = rag_service.source_payload([hit])

    assert payload == [
        {
            "citation": 1,
            "document_id": str(hit.document_id),
            "document": "source.pdf",
            "page": 3,
            "chunk_id": str(hit.chunk_id),
            "snippet": hit.content,
            "score": round(hit.score, 6),
        }
    ]


def _hit(chunk_number: int, file_name: str, page: int) -> rag_service.SearchHit:
    return rag_service.SearchHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        file_name=file_name,
        page_start=page,
        page_end=page,
        content=f"snippet {chunk_number}",
        token_count=10,
        score=0.75,
    )
