from functools import lru_cache
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

AIProvider = Literal["auto", "gemini", "openai"]
GeminiThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]
StorageBackend = Literal["s3", "cloudinary"]
CookieSameSite = Literal["lax", "strict", "none"]

_WEAK_JWT_SECRETS = {
    "dev-only-change-me",
    "dev-only-change-me-please-override-this-value",
    "dev-only-change-me-to-a-long-random-string",
    "changeme",
    "secret",
}

DEFAULT_DEV_JWT_SECRET = "dev-only-change-me-please-override-this-value"

# pgvector's VECTOR(1536) column and the embedding model are a hard contract.
EMBEDDING_DIMENSIONS = 1536


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "DocuMind AI"
    app_env: str = "development"
    log_level: str = "INFO"
    frontend_origin: str = "http://localhost:5173"
    cors_origins: str = ""

    # Security
    jwt_secret: str = DEFAULT_DEV_JWT_SECRET
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default=30, gt=0, le=10_080)
    refresh_token_expire_days: int = Field(default=14, gt=0, le=90)
    refresh_cookie_name: str = "documind_refresh"
    refresh_cookie_samesite: CookieSameSite = "lax"
    rate_limit_enabled: bool = True
    rate_limit_storage_uri: str = ""
    trusted_proxies: str = ""

    # Database
    database_url: str = "postgresql+asyncpg://documind:documind@localhost:5433/documind"
    database_url_sync: str = "postgresql+psycopg://documind:documind@localhost:5433/documind"

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_max_retries: int = Field(default=3, ge=0, le=10)
    celery_retry_backoff_seconds: int = Field(default=10, gt=0, le=3600)
    celery_retry_backoff_max_seconds: int = Field(default=120, gt=0, le=3600)
    celery_queue_name: str = "documents"
    celery_worker_concurrency: int = Field(default=2, ge=1, le=32)
    processing_stale_seconds: int = Field(default=900, gt=0, le=86_400)

    # AI provider ("auto" prefers Gemini when GEMINI_API_KEY is configured)
    ai_provider: AIProvider = "auto"

    # Gemini
    gemini_api_key: str = ""
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_price_per_million_tokens: float = Field(default=0.15, ge=0)
    gemini_chat_model: str = "gemini-4-hydrogen"
    gemini_thinking_level: GeminiThinkingLevel = "low"
    gemini_chat_max_tokens: int = Field(default=2048, gt=0, le=65_536)
    gemini_chat_input_price_per_million_tokens: float = Field(default=1.50, ge=0)
    gemini_chat_output_price_per_million_tokens: float = Field(default=7.50, ge=0)

    # OpenAI
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=EMBEDDING_DIMENSIONS, gt=0)
    embedding_batch_size: int = Field(default=64, gt=0, le=2048)
    embedding_max_concurrency: int = Field(default=5, gt=0, le=20)
    embedding_max_retries: int = Field(default=4, gt=0, le=10)
    embedding_price_per_million_tokens: float = Field(default=0.02, ge=0)
    chat_model: str = "gpt-4o-mini"
    chat_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    chat_max_tokens: int = Field(default=600, gt=0, le=4096)
    chat_max_retries: int = Field(default=4, gt=0, le=10)
    chat_input_price_per_million_tokens: float = Field(default=0.15, ge=0)
    chat_output_price_per_million_tokens: float = Field(default=0.60, ge=0)

    # Object storage: "s3" (S3/MinIO) or "cloudinary".
    storage_backend: StorageBackend = "s3"

    # S3 / MinIO
    s3_endpoint_url: str | None = "http://localhost:9000"
    s3_access_key_id: str = "minioadmin"
    s3_secret_access_key: str = "minioadmin"
    s3_bucket: str = "documind-documents"
    s3_region: str = "us-east-1"
    s3_use_ssl: bool = False
    s3_presign_expire_seconds: int = Field(default=900, gt=0, le=604_800)

    # Cloudinary (used when STORAGE_BACKEND=cloudinary)
    cloudinary_cloud_name: str = ""
    cloudinary_api_key: str = ""
    cloudinary_api_secret: str = ""
    cloudinary_folder: str = "documind"
    cloudinary_download_expire_seconds: int = Field(default=900, gt=0, le=604_800)

    # RAG defaults
    chunk_size_tokens: int = Field(default=500, gt=0)
    chunk_overlap_tokens: int = Field(default=100, ge=0)
    retrieval_top_k: int = Field(default=8, gt=0)
    retrieval_candidate_limit: int = Field(default=50, gt=0, le=500)
    retrieval_min_similarity: float = Field(default=0.3, ge=0.0, le=1.0)
    hnsw_ef_search: int = Field(default=40, gt=0, le=1000)
    hybrid_search_enabled: bool = True
    rrf_k: int = Field(default=60, gt=0, le=1000)
    lexical_candidate_limit: int = Field(default=50, gt=0, le=500)
    rerank_enabled: bool = True
    rerank_candidate_limit: int = Field(default=20, gt=0, le=500)

    # Summaries
    summary_max_input_chars: int = Field(default=12_000, gt=0)
    summary_batch_chars: int = Field(default=8_000, gt=0)

    # Upload limits
    max_upload_mb: int = Field(default=25, gt=0)
    max_pdf_pages: int = Field(default=500, gt=0)
    max_documents_per_user: int = Field(default=200, gt=0)
    max_total_upload_mb_per_user: int = Field(default=2048, gt=0)
    # Reject PDFs that embed JavaScript, launch actions or attachments. This is a
    # fast first line of defence; a dedicated scanner can be wired in later.
    upload_scan_enabled: bool = True

    # OCR fallback for scanned PDFs. Requires the `tesseract` binary in the
    # worker image (installed by backend/Dockerfile).
    ocr_enabled: bool = True
    ocr_dpi: int = Field(default=300, ge=100, le=600)
    ocr_min_chars_per_page: int = Field(default=40, ge=0, le=10_000)
    ocr_max_pages: int = Field(default=50, gt=0, le=1000)

    # Host header allow-list. "*" keeps local/dev friction low; set an explicit
    # comma-separated list in production.
    allowed_hosts: str = "*"

    # Observability
    sentry_dsn: str | None = None
    sentry_traces_sample_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    metrics_enabled: bool = True
    # When set, /metrics requires `Authorization: Bearer <token>`.
    metrics_token: str | None = None

    @field_validator(
        "ai_provider",
        "gemini_thinking_level",
        "refresh_cookie_samesite",
        "storage_backend",
        mode="before",
    )
    @classmethod
    def _normalize_lowercase_enum(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def _overlap_must_be_smaller_than_chunk(cls, value: int, info: ValidationInfo) -> int:
        chunk_size = info.data.get("chunk_size_tokens")
        if chunk_size is not None and value >= chunk_size:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        return value

    @model_validator(mode="after")
    def _harden_production_security(self) -> "Settings":
        if not self.is_production:
            return self

        if self.jwt_secret in _WEAK_JWT_SECRETS or len(self.jwt_secret) < 32:
            raise ValueError(
                "JWT_SECRET must be a random string of at least 32 characters in production"
            )
        if self.storage_backend == "s3" and (
            self.s3_access_key_id == "minioadmin" or self.s3_secret_access_key == "minioadmin"
        ):
            raise ValueError(
                "S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY must not use dev 'minioadmin' "
                "defaults in production"
            )
        if self.storage_backend == "cloudinary" and not self.cloudinary_configured:
            raise ValueError(
                "CLOUDINARY_CLOUD_NAME, CLOUDINARY_API_KEY and CLOUDINARY_API_SECRET "
                "must be configured when STORAGE_BACKEND=cloudinary in production"
            )
        if self.allowed_hosts.strip() == "*":
            raise ValueError(
                "ALLOWED_HOSTS must be set to explicit hostnames in production (not '*')"
            )
        provider = self.resolved_ai_provider
        if provider == "gemini" and not self.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY must be configured when AI_PROVIDER=gemini in production"
            )
        if provider == "openai" and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY must be configured when AI_PROVIDER=openai in production"
            )
        return self

    @model_validator(mode="after")
    def _lock_embedding_contract(self) -> "Settings":
        if self.embedding_dimensions != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"EMBEDDING_DIMENSIONS must be {EMBEDDING_DIMENSIONS}; "
                "changing it requires a vector-column migration"
            )
        return self

    @property
    def resolved_ai_provider(self) -> Literal["gemini", "openai"]:
        if self.ai_provider == "gemini":
            return "gemini"
        if self.ai_provider == "openai":
            return "openai"
        return "gemini" if self.gemini_api_key else "openai"

    @property
    def active_chat_model(self) -> str:
        if self.resolved_ai_provider == "gemini":
            return self.gemini_chat_model
        return self.chat_model

    @property
    def active_embedding_model(self) -> str:
        if self.resolved_ai_provider == "gemini":
            return self.gemini_embedding_model
        return self.embedding_model

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @property
    def allowed_hosts_list(self) -> list[str]:
        hosts = [host.strip() for host in self.allowed_hosts.split(",") if host.strip()]
        return hosts or ["*"]

    @property
    def cors_origins_list(self) -> list[str]:
        origins: list[str] = []
        for candidate in [self.frontend_origin, *self.cors_origins.split(",")]:
            cleaned = candidate.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
        return origins or ["http://localhost:5173"]

    @property
    def trusted_proxies_list(self) -> list[str]:
        return [item.strip() for item in self.trusted_proxies.split(",") if item.strip()]

    @property
    def cloudinary_configured(self) -> bool:
        return bool(
            self.cloudinary_cloud_name
            and self.cloudinary_api_key
            and self.cloudinary_api_secret
        )

    @property
    def download_url_expire_seconds(self) -> int:
        """Presigned/signed download lifetime for the active storage backend."""
        if self.storage_backend == "cloudinary":
            return self.cloudinary_download_expire_seconds
        return self.s3_presign_expire_seconds

    @property
    def effective_rate_limit_storage_uri(self) -> str:
        if self.rate_limit_storage_uri.strip():
            return self.rate_limit_storage_uri.strip()
        if self.is_production:
            return self.redis_url
        return "memory://"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
