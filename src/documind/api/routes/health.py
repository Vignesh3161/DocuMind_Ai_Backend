import logging
import secrets

from fastapi import APIRouter, Header, HTTPException, Response, status
from redis.asyncio import Redis
from sqlalchemy import text
from starlette.responses import PlainTextResponse

from documind.core.config import get_settings
from documind.core.metrics import metrics
from documind.db.session import AsyncSessionLocal
from documind.services import storage_service

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(tags=["health"])


@router.get("/healthz", summary="Liveness probe")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name, "environment": settings.app_env}


@router.get("/metrics", summary="Prometheus metrics", include_in_schema=False)
async def prometheus_metrics(
    authorization: str | None = Header(default=None),
) -> PlainTextResponse:
    """Expose in-process request metrics for scraping.

    Set ``METRICS_TOKEN`` to require a bearer token; otherwise restrict this
    endpoint at the network/proxy layer.
    """
    if not settings.metrics_enabled:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    if settings.metrics_token:
        expected = f"Bearer {settings.metrics_token}"
        if authorization is None or not secrets.compare_digest(authorization, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")


@router.get("/readyz", summary="Readiness probe")
async def readyz(response: Response) -> dict[str, object]:
    checks: dict[str, str] = {}

    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception:
        logger.warning("readiness check failed: database", exc_info=True)
        checks["database"] = "error"

    queue_depth: int | None = None
    redis_client = Redis.from_url(settings.redis_url)
    try:
        await redis_client.ping()
        checks["redis"] = "ok"
        try:
            queue_depth = int(await redis_client.llen(settings.celery_queue_name))
        except Exception:
            logger.warning("readiness check failed: queue depth", exc_info=True)
    except Exception:
        logger.warning("readiness check failed: redis", exc_info=True)
        checks["redis"] = "error"
    finally:
        await redis_client.aclose()

    metrics.set_queue_depth(queue_depth)

    try:
        await storage_service.healthcheck()
        checks["storage"] = "ok"
    except Exception:
        logger.warning("readiness check failed: storage", exc_info=True)
        checks["storage"] = "error"

    healthy = all(value == "ok" for value in checks.values())
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    provider = settings.resolved_ai_provider
    ai_configured = bool(
        settings.gemini_api_key if provider == "gemini" else settings.openai_api_key
    )

    return {
        "status": "ok" if healthy else "degraded",
        "checks": checks,
        "queue_depth": queue_depth,
        "ai": {"provider": provider, "configured": ai_configured},
    }
