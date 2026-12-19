from datetime import UTC, datetime, timedelta

import jwt
from httpx import AsyncClient, Response

from documind.core.config import get_settings

REGISTER_PAYLOAD = {
    "name": "Test User",
    "email": "test@example.com",
    "password": "supersecret",
}

settings = get_settings()


def _expired_token() -> str:
    now = datetime.now(UTC) - timedelta(hours=2)
    return jwt.encode(
        {"sub": "00000000-0000-0000-0000-000000000000", "exp": now, "type": "access"},
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )


async def _register(client: AsyncClient, **overrides: str) -> Response:
    payload = {**REGISTER_PAYLOAD, **overrides}
    return await client.post("/api/auth/register", json=payload)


async def test_register_returns_token_and_user(client: AsyncClient) -> None:
    response = await _register(client)

    assert response.status_code == 201
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] > 0
    assert body["access_token"]
    assert body["user"]["email"] == "test@example.com"
    assert body["user"]["role"] == "USER"
    assert "password" not in body["user"]
    assert "password_hash" not in body["user"]


async def test_register_rejects_duplicate_email(client: AsyncClient) -> None:
    assert (await _register(client)).status_code == 201

    response = await _register(client)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conflict"


async def test_register_normalizes_email_to_lowercase(client: AsyncClient) -> None:
    response = await _register(client, email="Mixed.Case@Example.COM")

    assert response.status_code == 201
    assert response.json()["user"]["email"] == "mixed.case@example.com"


async def test_register_validates_password_length(client: AsyncClient) -> None:
    response = await _register(client, password="short")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


async def test_login_returns_token_and_is_case_insensitive(client: AsyncClient) -> None:
    await _register(client)

    response = await client.post(
        "/api/auth/login",
        json={"email": "TEST@Example.com", "password": "supersecret"},
    )

    assert response.status_code == 200
    assert response.json()["access_token"]


async def test_login_rejects_wrong_password(client: AsyncClient) -> None:
    await _register(client)

    response = await client.post(
        "/api/auth/login",
        json={"email": "test@example.com", "password": "wrong-password"},
    )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


async def test_me_returns_current_user(client: AsyncClient) -> None:
    register = await _register(client)
    token = register.json()["access_token"]

    response = await client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["email"] == "test@example.com"


async def test_me_requires_authentication(client: AsyncClient) -> None:
    response = await client.get("/api/auth/me")

    assert response.status_code == 401


async def test_me_rejects_invalid_token(client: AsyncClient) -> None:
    response = await client.get(
        "/api/auth/me",
        headers={"Authorization": "Bearer not-a-jwt"},
    )

    assert response.status_code == 401


async def test_me_rejects_expired_token(client: AsyncClient) -> None:
    response = await client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {_expired_token()}"},
    )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
