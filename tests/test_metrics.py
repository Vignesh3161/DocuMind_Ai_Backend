from httpx import AsyncClient


async def test_metrics_endpoint_exposes_request_counters(client: AsyncClient) -> None:
    await client.get("/healthz")
    response = await client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    assert "documind_http_requests_total" in body
    assert 'route="/healthz"' in body
    assert "documind_http_requests_in_flight" in body


async def test_metrics_can_be_disabled(client: AsyncClient, monkeypatch) -> None:
    from documind.api.routes import health

    monkeypatch.setattr(health.settings, "metrics_enabled", False)
    response = await client.get("/metrics")

    assert response.status_code == 404


async def test_metrics_token_is_enforced(client: AsyncClient, monkeypatch) -> None:
    from documind.api.routes import health

    monkeypatch.setattr(health.settings, "metrics_token", "scrape-secret")

    denied = await client.get("/metrics")
    allowed = await client.get(
        "/metrics", headers={"Authorization": "Bearer scrape-secret"}
    )
    wrong = await client.get(
        "/metrics", headers={"Authorization": "Bearer not-the-token"}
    )

    assert denied.status_code == 401
    assert denied.headers["www-authenticate"] == "Bearer"
    assert allowed.status_code == 200
    assert wrong.status_code == 401
