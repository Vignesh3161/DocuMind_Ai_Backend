"""Validate local or production environment configuration without leaking secrets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

from documind.core.config import Settings


def _parse_env_keys(path: Path) -> set[str]:
    keys: set[str] = set()
    if not path.exists():
        return keys
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Malformed line in {path.name}: {line[:40]!r}")
        key = line.split("=", 1)[0].strip()
        if not key:
            raise ValueError(f"Empty variable name in {path.name}: {line[:40]!r}")
        keys.add(key.upper())
    return keys


def _resolve_example_file(root: Path) -> Path:
    for candidate in (root / ".env.example", root.parent / ".env.example"):
        if candidate.exists():
            return candidate
    return root / ".env.example"


def _resolve_env_file(root: Path) -> Path | None:
    for candidate in (root / ".env", root / "backend" / ".env"):
        if candidate.exists():
            return candidate
    return None


def validate_environment(
    root: Path,
    *,
    strict_prod: bool = False,
) -> tuple[bool, list[str], list[str]]:
    """Return (ok, warnings, errors) for the backend or monorepo environment."""
    warnings: list[str] = []
    errors: list[str] = []

    example_path = _resolve_example_file(root)
    env_path = _resolve_env_file(root)

    try:
        example_keys = _parse_env_keys(example_path)
    except ValueError as exc:
        errors.append(str(exc))
        example_keys = set()

    if env_path is not None:
        try:
            env_keys = _parse_env_keys(env_path)
            missing_from_env = sorted(example_keys - env_keys)
            if missing_from_env:
                warnings.append(
                    f"Keys present in .env.example but missing from "
                    f"{env_path.relative_to(root)}: " + ", ".join(missing_from_env)
                )
        except ValueError as exc:
            errors.append(str(exc))
    else:
        warnings.append(
            "Neither backend/.env nor .env exists (using environment variables and defaults)"
        )

    try:
        settings = (
            Settings(_env_file=env_path) if env_path is not None else Settings(_env_file=None)
        )
    except ValidationError as exc:
        errors.append(f"Settings validation failed: {exc}")
        return False, warnings, errors

    if strict_prod and not settings.is_production:
        errors.append("APP_ENV must be 'production' when --strict-prod is specified")

    provider = settings.resolved_ai_provider
    has_key = bool(
        settings.gemini_api_key if provider == "gemini" else settings.openai_api_key
    )
    if not has_key:
        message = (
            f"Active AI provider '{provider}' has no API key configured "
            f"({'GEMINI_API_KEY' if provider == 'gemini' else 'OPENAI_API_KEY'})"
        )
        if settings.is_production or strict_prod:
            errors.append(message)
        else:
            warnings.append(message)

    if settings.storage_backend == "cloudinary" and not settings.cloudinary_configured:
        message = (
            "STORAGE_BACKEND=cloudinary is selected but CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY or CLOUDINARY_API_SECRET is empty"
        )
        if settings.is_production or strict_prod:
            errors.append(message)
        else:
            warnings.append(message)

    if settings.is_production and not settings.rate_limit_enabled:
        warnings.append("RATE_LIMIT_ENABLED is false in production")

    return len(errors) == 0, warnings, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Backend (or monorepo) root containing .env.example and .env",
    )
    parser.add_argument(
        "--strict-prod",
        action="store_true",
        help="Require APP_ENV=production and production security guardrails",
    )
    args = parser.parse_args()

    ok, warnings, errors = validate_environment(args.root, strict_prod=args.strict_prod)
    for warning in warnings:
        print(f"[warn] {warning}")
    for error in errors:
        print(f"[error] {error}", file=sys.stderr)

    if ok:
        print("[ok] Environment configuration is valid.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
