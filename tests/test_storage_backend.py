import asyncio
from types import SimpleNamespace

import pytest

from documind.core.exceptions import StorageError
from documind.services import storage_service

# The autouse fake_storage fixture patches the public functions for every test,
# so keep references to the real dispatchers captured at import time.
_upload_pdf = storage_service.upload_pdf
_generate_download_url = storage_service.generate_download_url
_download_bytes = storage_service.download_bytes


def test_cloudinary_public_id_strips_extension_and_prefixes_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        storage_service, "settings", SimpleNamespace(cloudinary_folder="documind")
    )
    assert (
        storage_service._cloudinary_public_id("documents/user/doc.pdf")
        == "documind/documents/user/doc"
    )


def test_cloudinary_public_id_without_extension_or_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        storage_service, "settings", SimpleNamespace(cloudinary_folder="")
    )
    assert storage_service._cloudinary_public_id("documents/user/doc") == "documents/user/doc"


def test_upload_dispatches_to_cloudinary(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[bytes, str]] = []
    monkeypatch.setattr(storage_service, "_use_cloudinary", lambda: True)
    monkeypatch.setattr(
        storage_service,
        "_cloudinary_upload",
        lambda data, key: calls.append((data, key)),
    )

    asyncio.run(_upload_pdf(b"%PDF-1.4", "documents/u/d.pdf"))
    assert calls == [(b"%PDF-1.4", "documents/u/d.pdf")]


def test_download_url_dispatches_to_cloudinary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage_service, "_use_cloudinary", lambda: True)
    monkeypatch.setattr(
        storage_service, "_cloudinary_signed_url", lambda key: f"https://signed/{key}"
    )

    url = asyncio.run(_generate_download_url("documents/u/d.pdf"))
    assert url == "https://signed/documents/u/d.pdf"


def test_download_bytes_uses_cloudinary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(storage_service, "_use_cloudinary", lambda: True)
    monkeypatch.setattr(
        storage_service, "_cloudinary_download", lambda key: b"pdf:" + key.encode()
    )

    assert _download_bytes("documents/u/d.pdf") == b"pdf:documents/u/d.pdf"


def test_missing_cloudinary_credentials_raise_storage_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage_service, "_cloudinary_ready", False)
    monkeypatch.setattr(
        storage_service,
        "settings",
        SimpleNamespace(
            cloudinary_configured=False,
            cloudinary_cloud_name="",
            cloudinary_api_key="",
            cloudinary_api_secret="",
        ),
    )

    with pytest.raises(StorageError, match="not configured"):
        storage_service._configure_cloudinary()
