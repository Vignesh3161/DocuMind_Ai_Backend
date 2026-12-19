"""Optional observability integrations (Sentry), enabled by configuration."""

import logging

from documind.core.config import Settings

logger = logging.getLogger(__name__)


def init_observability(settings: Settings) -> None:
    """Initialise Sentry when a DSN is configured; never fail startup."""
    if not settings.sentry_dsn:
        return

    try:
        import sentry_sdk
    except ImportError:  # pragma: no cover - optional extra not installed
        logger.warning(
            "SENTRY_DSN is set but sentry-sdk is not installed; "
            "install the 'observability' extra"
        )
        return

    sentry_sdk.init(
        dsn=settings.sentry_dsn,
        environment=settings.app_env,
        traces_sample_rate=settings.sentry_traces_sample_rate,
        send_default_pii=False,
    )
    logger.info("Sentry initialised", extra={"environment": settings.app_env})
