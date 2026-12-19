"""Periodic housekeeping tasks (run by Celery beat or an external scheduler)."""

from datetime import UTC, datetime

from sqlalchemy import delete

from documind.db.models.refresh_token import RefreshToken
from documind.db.sync_session import SyncSessionLocal
from documind.workers.celery_app import celery_app


@celery_app.task(name="documind.purge_refresh_tokens")
def purge_refresh_tokens() -> int:
    """Delete expired refresh tokens so the table cannot grow unbounded."""
    with SyncSessionLocal() as session:
        result = session.execute(
            delete(RefreshToken).where(RefreshToken.expires_at < datetime.now(UTC))
        )
        session.commit()
        return int(getattr(result, "rowcount", 0) or 0)
