from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from documind.core.config import get_settings
from documind.core.exceptions import ConflictError, UnauthorizedError
from documind.core.security import (
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    verify_password,
)
from documind.db.models.refresh_token import RefreshToken
from documind.db.models.user import User
from documind.schemas.auth import RegisterRequest

settings = get_settings()

# Verifying against a dummy hash keeps failed logins closer to constant time.
_DUMMY_HASH = hash_password("documind-dummy-password")


async def register_user(db: AsyncSession, payload: RegisterRequest) -> User:
    email = payload.email.strip().lower()

    existing = await db.scalar(select(User).where(User.email == email))
    if existing is not None:
        raise ConflictError("An account with this email already exists")

    user = User(
        name=payload.name,
        email=email,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return user


async def authenticate_user(db: AsyncSession, *, email: str, password: str) -> User:
    user = await db.scalar(select(User).where(User.email == email.strip().lower()))

    if user is None:
        verify_password(password, _DUMMY_HASH)
        raise UnauthorizedError("Invalid email or password")

    if not verify_password(password, user.password_hash):
        raise UnauthorizedError("Invalid email or password")

    return user


def _as_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes; treat stored values as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _refresh_expiry() -> datetime:
    return datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days)


async def issue_refresh_token(db: AsyncSession, user: User) -> str:
    """Create and persist a refresh token, returning the raw value once."""
    raw = generate_refresh_token()
    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=hash_refresh_token(raw),
            expires_at=_refresh_expiry(),
        )
    )
    await db.commit()
    return raw


async def rotate_refresh_token(db: AsyncSession, raw_token: str) -> tuple[User, str]:
    """Exchange a valid refresh token for a new pair (old one is revoked)."""
    if not raw_token:
        raise UnauthorizedError("Missing refresh token")

    now = datetime.now(UTC)
    record = await db.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(raw_token))
    )
    if record is None:
        raise UnauthorizedError("Invalid or expired refresh token")

    if record.revoked_at is not None or _as_utc(record.expires_at) <= now:
        # A revoked token was replayed: assume theft and revoke the family.
        await db.execute(
            update(RefreshToken)
            .where(
                RefreshToken.user_id == record.user_id,
                RefreshToken.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        await db.commit()
        raise UnauthorizedError("Invalid or expired refresh token")

    user = await db.get(User, record.user_id)
    if user is None:
        raise UnauthorizedError("User no longer exists")

    new_raw = generate_refresh_token()
    replacement = RefreshToken(
        user_id=user.id,
        token_hash=hash_refresh_token(new_raw),
        expires_at=_refresh_expiry(),
    )
    db.add(replacement)
    await db.flush()

    record.revoked_at = now
    record.replaced_by_id = replacement.id
    await db.commit()
    return user, new_raw


async def revoke_refresh_token(db: AsyncSession, raw_token: str) -> None:
    """Revoke a single refresh token (idempotent)."""
    if not raw_token:
        return
    await db.execute(
        update(RefreshToken)
        .where(
            RefreshToken.token_hash == hash_refresh_token(raw_token),
            RefreshToken.revoked_at.is_(None),
        )
        .values(revoked_at=datetime.now(UTC))
    )
    await db.commit()


async def purge_expired_refresh_tokens(db: AsyncSession) -> int:
    """Delete refresh-token rows that can no longer be used. Returns the count."""
    result = await db.execute(
        delete(RefreshToken).where(RefreshToken.expires_at < datetime.now(UTC))
    )
    await db.commit()
    return int(getattr(result, "rowcount", 0) or 0)
