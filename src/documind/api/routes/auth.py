from typing import Literal, cast

from fastapi import APIRouter, Request, Response, status

from documind.api.deps import CurrentUser, DbSession
from documind.core.audit import audit
from documind.core.config import get_settings
from documind.core.rate_limit import limiter
from documind.core.security import create_access_token
from documind.db.models.user import User
from documind.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserResponse
from documind.services.auth_service import (
    authenticate_user,
    issue_refresh_token,
    register_user,
    revoke_refresh_token,
    rotate_refresh_token,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])
settings = get_settings()

COOKIE_PATH = "/api/auth"


def _auth_response(user: User) -> TokenResponse:
    return TokenResponse(
        access_token=create_access_token(user.id),
        expires_in=settings.access_token_expire_minutes * 60,
        user=UserResponse.model_validate(user),
    )


def _email_domain(email: str) -> str:
    """Return just the domain so failed-login audits avoid storing an address."""
    _, _, domain = email.partition("@")
    return domain.lower() or "unknown"


def _set_refresh_cookie(response: Response, raw_token: str) -> None:
    """Store the refresh token in an httpOnly, scoped cookie."""
    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=raw_token,
        max_age=settings.refresh_token_expire_days * 24 * 60 * 60,
        httponly=True,
        secure=settings.is_production,
        samesite=cast(
            Literal["lax", "strict", "none"],
            settings.refresh_cookie_samesite.lower(),
        ),
        path=COOKIE_PATH,
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(settings.refresh_cookie_name, path=COOKIE_PATH)


async def _deliver_session(db: DbSession, user: User, response: Response) -> TokenResponse:
    raw_token = await issue_refresh_token(db, user)
    _set_refresh_cookie(response, raw_token)
    return _auth_response(user)


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an account",
)
@limiter.limit("5/minute")
async def register(
    request: Request,
    payload: RegisterRequest,
    db: DbSession,
    response: Response,
) -> TokenResponse:
    user = await register_user(db, payload)
    audit("auth.register", user_id=str(user.id))
    return await _deliver_session(db, user, response)


@router.post("/login", response_model=TokenResponse, summary="Sign in")
@limiter.limit("10/minute")
async def login(
    request: Request,
    payload: LoginRequest,
    db: DbSession,
    response: Response,
) -> TokenResponse:
    try:
        user = await authenticate_user(
            db, email=payload.email, password=payload.password
        )
    except Exception:
        audit("auth.login_failed", email_domain=_email_domain(payload.email))
        raise
    audit("auth.login", user_id=str(user.id))
    return await _deliver_session(db, user, response)


@router.post("/refresh", response_model=TokenResponse, summary="Rotate a refresh token")
@limiter.limit("30/minute")
async def refresh(
    request: Request,
    db: DbSession,
    response: Response,
) -> TokenResponse:
    raw_token = request.cookies.get(settings.refresh_cookie_name, "")
    try:
        user, new_token = await rotate_refresh_token(db, raw_token)
    except Exception:
        audit("auth.refresh_failed")
        _clear_refresh_cookie(response)
        raise
    audit("auth.refresh", user_id=str(user.id))
    _set_refresh_cookie(response, new_token)
    return _auth_response(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT, summary="Sign out")
async def logout(request: Request, db: DbSession, response: Response) -> None:
    await revoke_refresh_token(db, request.cookies.get(settings.refresh_cookie_name, ""))
    audit("auth.logout")
    _clear_refresh_cookie(response)


@router.get("/me", response_model=UserResponse, summary="Current user")
async def me(current_user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(current_user)
