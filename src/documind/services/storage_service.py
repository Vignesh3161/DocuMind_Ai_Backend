"""Private document storage for S3/MinIO or Cloudinary.

The backend is selected with ``STORAGE_BACKEND``:

* ``s3`` (default) — boto3 against S3 or MinIO.
* ``cloudinary`` — the Cloudinary SDK, storing PDFs as private image assets
  and serving them through expiring signed download URLs.

Both boto3 and the Cloudinary SDK are synchronous, so network calls are pushed
to a worker thread. The API layer only ever sees async functions here.
"""

import logging
import time
import urllib.request
from typing import Any

import boto3
import cloudinary
import cloudinary.api
import cloudinary.uploader
import cloudinary.utils
from anyio import to_thread
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from documind.core.config import get_settings
from documind.core.exceptions import StorageError

logger = logging.getLogger(__name__)
settings = get_settings()

_s3_client: Any = None
_cloudinary_ready = False


def _storage_error(exc: Exception) -> StorageError:
    logger.warning("object storage operation failed", exc_info=exc)
    return StorageError("Document storage is unavailable. Please try again.")


# ---------------------------------------------------------------------------
# S3 / MinIO
# ---------------------------------------------------------------------------


def _get_s3_client() -> Any:
    global _s3_client
    if _s3_client is None:
        config = Config(
            signature_version="s3v4",
            connect_timeout=3,
            read_timeout=15,
            retries={"max_attempts": 3, "mode": "standard"},
            # MinIO and most local S3 clones only support path-style addressing.
            s3={"addressing_style": "path" if settings.s3_endpoint_url else "auto"},
        )
        _s3_client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url or None,
            aws_access_key_id=settings.s3_access_key_id or None,
            aws_secret_access_key=settings.s3_secret_access_key or None,
            region_name=settings.s3_region,
            use_ssl=settings.s3_use_ssl,
            config=config,
        )
    return _s3_client


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))


def _create_bucket(client: Any) -> None:
    params: dict[str, Any] = {"Bucket": settings.s3_bucket}
    if settings.s3_region and settings.s3_region != "us-east-1":
        params["CreateBucketConfiguration"] = {"LocationConstraint": settings.s3_region}
    client.create_bucket(**params)


def _s3_put(data: bytes, key: str) -> None:
    client = _get_s3_client()

    def put() -> None:
        client.put_object(
            Bucket=settings.s3_bucket,
            Key=key,
            Body=data,
            ContentType="application/pdf",
        )

    try:
        put()
    except ClientError as exc:
        if _error_code(exc) != "NoSuchBucket":
            raise _storage_error(exc) from exc
        # Local/dev convenience: create the bucket the first time it is needed.
        try:
            _create_bucket(client)
            put()
        except (BotoCoreError, ClientError) as retry_exc:
            raise _storage_error(retry_exc) from retry_exc
    except BotoCoreError as exc:
        raise _storage_error(exc) from exc


def _s3_delete(key: str) -> None:
    try:
        _get_s3_client().delete_object(Bucket=settings.s3_bucket, Key=key)
    except (BotoCoreError, ClientError) as exc:
        raise _storage_error(exc) from exc


def _s3_presign(key: str) -> str:
    try:
        url = _get_s3_client().generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.s3_bucket, "Key": key},
            ExpiresIn=settings.s3_presign_expire_seconds,
        )
    except (BotoCoreError, ClientError) as exc:
        raise _storage_error(exc) from exc
    return str(url)


def _s3_download(key: str) -> bytes:
    try:
        response = _get_s3_client().get_object(Bucket=settings.s3_bucket, Key=key)
        body: bytes = response["Body"].read()
    except (BotoCoreError, ClientError) as exc:
        raise _storage_error(exc) from exc
    return body


def _s3_healthcheck() -> None:
    try:
        _get_s3_client().head_bucket(Bucket=settings.s3_bucket)
    except (BotoCoreError, ClientError) as exc:
        raise _storage_error(exc) from exc


# ---------------------------------------------------------------------------
# Cloudinary
# ---------------------------------------------------------------------------


def _configure_cloudinary() -> None:
    global _cloudinary_ready
    if _cloudinary_ready:
        return
    if not settings.cloudinary_configured:
        raise StorageError(
            "Cloudinary storage is not configured. Set CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY and CLOUDINARY_API_SECRET."
        )
    cloudinary.config(
        cloud_name=settings.cloudinary_cloud_name,
        api_key=settings.cloudinary_api_key,
        api_secret=settings.cloudinary_api_secret,
        secure=True,
    )
    _cloudinary_ready = True


def _cloudinary_public_id(key: str) -> str:
    """Map a storage key (``documents/<user>/<id>.pdf``) to a Cloudinary id."""
    public_id = key[:-4] if key.lower().endswith(".pdf") else key
    folder = settings.cloudinary_folder.strip().strip("/")
    return f"{folder}/{public_id}" if folder else public_id


def _cloudinary_upload(data: bytes, key: str) -> None:
    _configure_cloudinary()
    try:
        cloudinary.uploader.upload(
            data,
            public_id=_cloudinary_public_id(key),
            resource_type="image",
            type="private",
            format="pdf",
            overwrite=True,
        )
    except Exception as exc:
        raise _storage_error(exc) from exc


def _cloudinary_delete(key: str) -> None:
    _configure_cloudinary()
    try:
        cloudinary.uploader.destroy(
            _cloudinary_public_id(key),
            resource_type="image",
            type="private",
            invalidate=True,
        )
    except Exception as exc:
        raise _storage_error(exc) from exc


def _cloudinary_signed_url(key: str) -> str:
    _configure_cloudinary()
    try:
        url = cloudinary.utils.private_download_url(
            _cloudinary_public_id(key),
            "pdf",
            resource_type="image",
            type="private",
            expires_at=int(time.time()) + settings.cloudinary_download_expire_seconds,
        )
    except Exception as exc:
        raise _storage_error(exc) from exc
    return str(url)


def _cloudinary_download(key: str) -> bytes:
    url = _cloudinary_signed_url(key)
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return bytes(response.read())
    except Exception as exc:
        raise _storage_error(exc) from exc


def _cloudinary_healthcheck() -> None:
    _configure_cloudinary()
    try:
        cloudinary.api.ping()
    except Exception as exc:
        raise _storage_error(exc) from exc


# ---------------------------------------------------------------------------
# Public API (dispatches on STORAGE_BACKEND)
# ---------------------------------------------------------------------------


def _use_cloudinary() -> bool:
    return settings.storage_backend == "cloudinary"


async def upload_pdf(data: bytes, key: str) -> None:
    if _use_cloudinary():
        await to_thread.run_sync(_cloudinary_upload, data, key)
    else:
        await to_thread.run_sync(_s3_put, data, key)


async def delete_object(key: str) -> None:
    if _use_cloudinary():
        await to_thread.run_sync(_cloudinary_delete, key)
    else:
        await to_thread.run_sync(_s3_delete, key)


async def generate_download_url(key: str) -> str:
    if _use_cloudinary():
        return await to_thread.run_sync(_cloudinary_signed_url, key)
    return await to_thread.run_sync(_s3_presign, key)


async def healthcheck() -> None:
    if _use_cloudinary():
        await to_thread.run_sync(_cloudinary_healthcheck)
    else:
        await to_thread.run_sync(_s3_healthcheck)


def download_bytes(key: str) -> bytes:
    """Synchronous download for Celery workers."""
    if _use_cloudinary():
        return _cloudinary_download(key)
    return _s3_download(key)
