"""Structured audit events for security-relevant actions.

Audit records deliberately contain identifiers and metadata only — never
passwords, tokens, document text or full email addresses.
"""

import structlog

logger = structlog.get_logger("documind.audit")


def audit(action: str, **fields: object) -> None:
    """Emit one structured audit record."""
    logger.info("audit", action=action, **fields)
