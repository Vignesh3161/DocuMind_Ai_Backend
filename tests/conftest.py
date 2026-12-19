import hashlib
import os
import uuid
from collections.abc import AsyncIterator

# Isolate tests from developer .env production overrides before importing settings.
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")
os.environ.setdefault("RATE_LIMIT_STORAGE_URI", "memory://")

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

import documind.db.models  # noqa: F401  (register models on Base.metadata)
from documind.core.rate_limit import limiter
from documind.db.base import Base
from documind.db.models.document import Document
from documind.db.session import get_db
from documind.main import create_app
from documind.services import (
    ingestion_service,
    llm_service,
    processing_service,
    storage_service,
    task_service,
    vector_search_service,
)
from documind.services.embedding_service import EmbeddingResult
from documind.services.llm_service import CompletionResult, CompletionUsage, StreamChunk

# Auth tests exercise login/register repeatedly; disable throttling in tests.
limiter.enabled = False


class FakeStorage:
    """In-memory stand-in for S3/MinIO used by document tests."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def upload_pdf(self, data: bytes, key: str) -> None:
        self.objects[key] = data

    async def delete_object(self, key: str) -> None:
        self.objects.pop(key, None)
        self.deleted.append(key)

    async def generate_download_url(self, key: str) -> str:
        return f"https://storage.test/{key}"

    async def healthcheck(self) -> None:
        return None

    def download_bytes(self, key: str) -> bytes:
        return self.objects[key]


@pytest.fixture
def fake_storage(monkeypatch: pytest.MonkeyPatch) -> FakeStorage:
    fake = FakeStorage()
    monkeypatch.setattr(storage_service, "upload_pdf", fake.upload_pdf)
    monkeypatch.setattr(storage_service, "delete_object", fake.delete_object)
    monkeypatch.setattr(storage_service, "generate_download_url", fake.generate_download_url)
    monkeypatch.setattr(storage_service, "healthcheck", fake.healthcheck)
    monkeypatch.setattr(storage_service, "download_bytes", fake.download_bytes)
    return fake


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Deterministic 1536-dim vectors so tests never call OpenAI.

    Vectors are derived from the text so identical text yields identical vectors
    and search ordering is meaningful.
    """

    def _vector(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [round((digest[index % len(digest)] / 255.0) * 2 - 1, 6) for index in range(1536)]

    async def fake_embed_texts(texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(
            vectors=[_vector(text) for text in texts],
            prompt_tokens=sum(max(1, len(text) // 4) for text in texts),
            model="text-embedding-3-small",
        )

    monkeypatch.setattr(ingestion_service, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(vector_search_service, "embed_texts", fake_embed_texts)


class FakeChat:
    """Deterministic LLM stand-in shared by chat tests."""

    def __init__(self) -> None:
        self.answer = "Employees are eligible for annual leave [1]."
        self.prompt_tokens = 120
        self.completion_tokens = 24
        self.complete_calls: list[list[dict[str, str]]] = []
        self.stream_calls: list[list[dict[str, str]]] = []
        self.fail: Exception | None = None

    def deltas(self) -> list[str]:
        words = self.answer.split(" ")
        return [word if index == 0 else f" {word}" for index, word in enumerate(words)]


@pytest.fixture(autouse=True)
def fake_chat(monkeypatch: pytest.MonkeyPatch) -> FakeChat:
    fake = FakeChat()

    async def complete(messages: list[dict[str, str]]) -> CompletionResult:
        fake.complete_calls.append(messages)
        if fake.fail is not None:
            raise fake.fail
        return CompletionResult(
            content=fake.answer,
            model=llm_service.settings.chat_model,
            prompt_tokens=fake.prompt_tokens,
            completion_tokens=fake.completion_tokens,
        )

    async def stream_completion(messages: list[dict[str, str]]) -> AsyncIterator[StreamChunk]:
        fake.stream_calls.append(messages)
        if fake.fail is not None:
            raise fake.fail
        for delta in fake.deltas():
            yield StreamChunk(delta=delta)
        yield StreamChunk(
            delta="",
            usage=CompletionUsage(
                prompt_tokens=fake.prompt_tokens,
                completion_tokens=fake.completion_tokens,
            ),
        )

    monkeypatch.setattr(llm_service, "complete", complete)
    monkeypatch.setattr(llm_service, "stream_completion", stream_completion)
    return fake


@pytest.fixture
async def db_engine() -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
def session_factory(db_engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(bind=db_engine, expire_on_commit=False)


@pytest.fixture(autouse=True)
def fake_task_queue(
    monkeypatch: pytest.MonkeyPatch,
    fake_storage: FakeStorage,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    """Run queued documents inline so API tests observe completed uploads.

    Worker-specific behaviour is covered separately in test_workers.py.
    """

    async def process_inline(document_id: uuid.UUID) -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return
            data = fake_storage.objects.get(document.storage_key)
            if data is None:
                return
            await processing_service.process_document(session, document, data)

    monkeypatch.setattr(task_service, "enqueue_document", process_inline)


@pytest.fixture
async def client(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncClient]:
    async def override_get_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client

    app.dependency_overrides.clear()
