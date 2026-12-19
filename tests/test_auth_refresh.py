from httpx import AsyncClient

from documind.core.config import get_settings

settings = get_settings()

REGISTER_PAYLOAD = {
    "name": "Refresh User",
    "email": "refresh@example.com",
    "password": "supersecret",
}


async def _register(client: AsyncClient, email: str = "refresh@example.com") -> None:
    response = await client.post(
        "/api/auth/register",
        json={**REGISTER_PAYLOAD, "email": email},
    )
    assert response.status_code == 201


def _refresh_cookie(client: AsyncClient) -> str:
    token = client.cookies.get(settings.refresh_cookie_name)
    assert token
    return token


async def test_register_sets_http_only_refresh_cookie(client: AsyncClient) -> None:
    response = await client.post("/api/auth/register", json=REGISTER_PAYLOAD)

    set_cookie = response.headers.get("set-cookie", "")
    assert settings.refresh_cookie_name in set_cookie
    assert "HttpOnly" in set_cookie
    assert "Path=/api/auth" in set_cookie


async def test_refresh_rotates_the_token(client: AsyncClient) -> None:
    await _register(client)
    original = _refresh_cookie(client)

    response = await client.post("/api/auth/refresh")

    assert response.status_code == 200
    body = response.json()
    assert body["access_token"]
    assert body["user"]["email"] == "refresh@example.com"
    rotated = _refresh_cookie(client)
    assert rotated != original


async def test_replaying_a_rotated_token_is_rejected(client: AsyncClient) -> None:
    await _register(client)
    original = _refresh_cookie(client)
    assert (await client.post("/api/auth/refresh")).status_code == 200

    # Put the old token back as if an attacker had captured it.
    client.cookies.set(settings.refresh_cookie_name, original, path="/api/auth")
    replay = await client.post("/api/auth/refresh")

    assert replay.status_code == 401
    assert replay.json()["error"]["code"] == "unauthorized"


async def test_refresh_without_cookie_is_rejected(client: AsyncClient) -> None:
    response = await client.post("/api/auth/refresh")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


async def test_logout_revokes_the_refresh_token(client: AsyncClient) -> None:
    await _register(client)
    token = _refresh_cookie(client)

    logout = await client.post("/api/auth/logout")

    assert logout.status_code == 204
    client.cookies.set(settings.refresh_cookie_name, token, path="/api/auth")
    refresh = await client.post("/api/auth/refresh")
    assert refresh.status_code == 401
