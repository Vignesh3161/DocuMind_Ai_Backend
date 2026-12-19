"""Celery application for document ingestion."""

from celery import Celery

from documind.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "documind",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["documind.workers.document_tasks", "documind.workers.maintenance_tasks"],
)

celery_app.conf.update(
    task_default_queue="documents",
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Late acknowledgement + reject-on-lost means a crashed worker's message is
    # redelivered instead of silently disappearing.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_ignore_result=True,
    broker_connection_retry_on_startup=True,
    beat_schedule={
        "purge-expired-refresh-tokens": {
            "task": "documind.purge_refresh_tokens",
            "schedule": 86_400.0,
        }
    },
    broker_transport_options={
        "max_retries": 3,
        "interval_start": 0,
        "interval_step": 1,
        "interval_max": 3,
    },
)
