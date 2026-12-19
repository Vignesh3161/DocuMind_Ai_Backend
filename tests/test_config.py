import pytest
from pydantic import ValidationError

from documind.core.config import Settings


def _settings(**kwargs: object) -> Settings:
    """Build settings without picking up the developer's .env file."""
    kwargs.setdefault("rate_limit_storage_uri", "")
    return Settings(_env_file=None, **kwargs)  # type: ignore[arg-type]


def test_production_rejects_weak_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        _settings(app_env="production", jwt_secret="dev-only-change-me")


def test_production_rejects_short_jwt_secret() -> None:
    with pytest.raises(ValidationError):
        _settings(app_env="production", jwt_secret="too-short")


def test_production_accepts_strong_jwt_secret() -> None:
    settings = _settings(
        app_env="production",
        jwt_secret="a" * 48,
        s3_access_key_id="prod-access-key",
        s3_secret_access_key="prod-secret-key",
        allowed_hosts="api.example.com",
        gemini_api_key="AQ.prod-key",
    )

    assert settings.is_production
    assert settings.effective_rate_limit_storage_uri == settings.redis_url


def test_production_rejects_dev_s3_or_wildcard_hosts_or_missing_ai_key() -> None:
    base = {
        "app_env": "production",
        "jwt_secret": "a" * 48,
        "s3_access_key_id": "prod-access-key",
        "s3_secret_access_key": "prod-secret-key",
        "allowed_hosts": "api.example.com",
        "gemini_api_key": "AQ.prod-key",
    }

    with pytest.raises(ValidationError, match="minioadmin"):
        _settings(**{**base, "s3_access_key_id": "minioadmin"})

    with pytest.raises(ValidationError, match="ALLOWED_HOSTS"):
        _settings(**{**base, "allowed_hosts": "*"})

    with pytest.raises(ValidationError, match="GEMINI_API_KEY"):
        _settings(**{**base, "ai_provider": "gemini", "gemini_api_key": ""})


def test_cloudinary_backend_requires_credentials_in_production() -> None:
    base = {
        "app_env": "production",
        "jwt_secret": "a" * 48,
        "allowed_hosts": "api.example.com",
        "gemini_api_key": "AQ.prod-key",
        "storage_backend": "cloudinary",
    }

    with pytest.raises(ValidationError, match="CLOUDINARY"):
        _settings(**base)

    # Cloudinary replaces S3, so the dev minioadmin defaults are irrelevant.
    settings = _settings(
        **base,
        cloudinary_cloud_name="demo",
        cloudinary_api_key="1234567890",
        cloudinary_api_secret="secret",
    )
    assert settings.cloudinary_configured
    assert settings.download_url_expire_seconds == settings.cloudinary_download_expire_seconds


def test_storage_backend_is_normalized() -> None:
    settings = _settings(storage_backend="Cloudinary")  # type: ignore[arg-type]
    assert settings.storage_backend == "cloudinary"


def test_cors_origins_list_merges_and_deduplicates() -> None:
    settings = _settings(
        frontend_origin="https://app.example.com/",
        cors_origins="https://admin.example.com, https://app.example.com",
    )
    assert settings.cors_origins_list == [
        "https://app.example.com",
        "https://admin.example.com",
    ]


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError):
        _settings(chunk_size_tokens=500, chunk_overlap_tokens=500)


def test_embedding_dimensions_are_locked() -> None:
    with pytest.raises(ValidationError):
        _settings(embedding_dimensions=1024)


def test_ai_provider_auto_prefers_gemini_when_configured() -> None:
    gemini_only = _settings(ai_provider="auto", gemini_api_key="AQ.test", openai_api_key="")
    assert gemini_only.resolved_ai_provider == "gemini"
    assert gemini_only.active_chat_model == "gemini-4-hydrogen"
    assert gemini_only.active_embedding_model == "gemini-embedding-001"

    openai_only = _settings(ai_provider="auto", gemini_api_key="", openai_api_key="sk-test")
    assert openai_only.resolved_ai_provider == "openai"
    assert openai_only.active_chat_model == "gpt-4o-mini"
    assert openai_only.active_embedding_model == "text-embedding-3-small"

    forced_openai = _settings(
        ai_provider="OPENAI",
        gemini_api_key="AQ.test",
        openai_api_key="sk-test",
    )
    assert forced_openai.resolved_ai_provider == "openai"


def test_ai_provider_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError):
        _settings(ai_provider="unknown")  # type: ignore[arg-type]
