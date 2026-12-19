"""Synchronous SQLAlchemy engine used by Celery workers.

The API and the worker intentionally use separate engines: asyncpg for FastAPI
and psycopg for the prefork worker processes.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from documind.core.config import get_settings

settings = get_settings()

engine = create_engine(
    settings.database_url_sync,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

SyncSessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    expire_on_commit=False,
    autoflush=False,
)
