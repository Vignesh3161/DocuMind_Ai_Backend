from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import AsyncClient

from documind.core import rate_limit
from documind.services import vector_search_service
from documind.services.embedding_service import EmbeddingError


def _fake_request(peer_ip: str, forwarded_for: str | None = None) -> SimpleNamespace:
    headers = {"x-forwarded-for": forwarded_for} if forwarded_for is not None else {}
    return SimpleNamespace(
        client=SimpleNamespace(host=peer_ip),
        headers=headers,
    )


def test_get_client_ip_ignores_untrusted_proxy_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rate_limit.settings, "trusted_proxies", "")
    request = _fake_request("10.0.0.5", "203.0.113.9, 10.0.0.5")

    assert rate_limit.get_client_ip(request) == "10.0.0.5"  # type: ignore[arg-type]


def test_get_client_ip_honors_trusted_proxy_cidr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rate_limit.settings, "trusted_proxies", "10.0.0.0/8")
    request = _fake_request("10.0.0.5", "203.0.113.9, 10.0.0.5")

    assert rate_limit.get_client_ip(request) == "203.0.113.9"  # type: ignore[arg-type]


async def test_search_wraps_embedding_error_as_502_ai_error(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register = await client.post(
        "/api/auth/register",
        json={
            "name": "Search Error User",
            "email": "search-err@example.com",
            "password": "supersecret",
        },
    )
    assert register.status_code == 201
    token = register.json()["access_token"]

    async def fail_search(*args: object, **kwargs: object) -> object:
        raise EmbeddingError("Upstream embedding provider unavailable")

    monkeypatch.setattr(vector_search_service, "search_chunks", fail_search)

    response = await client.post(
        "/api/search",
        headers={"Authorization": f"Bearer {token}"},
        json={"query": "leave policy"},
    )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "ai_error"


def test_check_env_validates_repo_env() -> None:
    from scripts.check_env import validate_environment

    backend_root = Path(__file__).resolve().parents[1]
    ok, _warnings, errors = validate_environment(backend_root, strict_prod=False)
    assert ok, errors
