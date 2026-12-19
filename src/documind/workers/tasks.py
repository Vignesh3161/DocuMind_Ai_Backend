from documind.workers.celery_app import celery_app


@celery_app.task(name="documind.ping")
def ping() -> str:
    """Smoke-test task used to verify the worker wiring."""
    return "pong"
