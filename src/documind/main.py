from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from anyio import to_thread
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
from sqlalchemy import text
from starlette.middleware.trustedhost import TrustedHostMiddleware

from documind import __version__
from documind.api.router import api_router
from documind.core.config import Settings, get_settings
from documind.core.exceptions import register_exception_handlers
from documind.core.logging import configure_logging
from documind.core.middleware import (
    MetricsMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from documind.core.observability import init_observability
from documind.core.rate_limit import limiter, rate_limit_exceeded_handler

settings = get_settings()


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    active_settings = custom_settings or settings
    configure_logging(active_settings.log_level, json_logs=active_settings.is_production)
    init_observability(active_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        from documind.db.session import engine
        from documind.services import gemini_client, openai_client

        if active_settings.app_env.lower() != "test":
            with suppress(Exception):
                async with engine.connect() as conn:
                    await conn.execute(text("SELECT 1"))
            if active_settings.resolved_ai_provider == "gemini" and active_settings.gemini_api_key:
                with suppress(Exception):
                    gemini_client.get_client()

            def _warm_broker() -> None:
                from documind.workers.celery_app import celery_app

                with celery_app.connection_or_acquire() as conn:
                    conn.ensure_connection(max_retries=1)

            with suppress(Exception):
                await to_thread.run_sync(_warm_broker)

        yield

        await gemini_client.aclose()
        await openai_client.aclose()
        await engine.dispose()

    app = FastAPI(
        title=active_settings.app_name,
        version=__version__,
        description="DocuMind AI — RAG document assistant API",
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=active_settings.allowed_hosts_list)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(MetricsMiddleware)
    app.add_middleware(
        SecurityHeadersMiddleware,
        production=active_settings.is_production,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    register_exception_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
