"""Scoping / auth seam.

The agent and every tool receives ``AuthContext`` — never trusting a
``user_id`` field from the request body. Today the only producer is a
DEV-ONLY middleware that reads ``X-User-Id``. A hard ``env != prod``
assertion makes sure this middleware CANNOT run in production; real
auth (FastAPI dependency checking a JWT, fetching the user, asserting
role == "umkm") replaces this dependency once your teammates wire auth
into the parent application.

Design intent: when real auth lands, only ``auth_dep`` changes — every
tool, the agent graph, and the validators stay untouched because they
depend on ``AuthContext``, not on how it was produced.
"""
from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from fastapi import Depends, Header, HTTPException, status

from app.core.config import Settings, get_settings


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    role: str

    def assert_umkm(self) -> None:
        if self.role != "umkm":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only UMKM (business owner) accounts may use the chat assistant.",
            )

    def assert_can_access(self, user_id: str) -> None:
        if user_id != self.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"auth.user_id {self.user_id!r} != requested user_id {user_id!r}"
                ),
            )


def _validate_uuid(user_id: str) -> str:
    """Validate that user_id is a valid UUID string (DB column is UUID type)."""
    try:
        return str(UUID(user_id))
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"X-User-Id must be a valid UUID, got {user_id!r}",
        )


async def auth_dep(
    x_user_id: str = Header(default="", alias="X-User-Id"),
    settings: Settings = Depends(get_settings),
) -> AuthContext:
    """DEV-ONLY auth dependency. Reads ``X-User-Id`` header.

    Hard-gated: refuses to run outside ``env == "dev"``. When real auth
    is wired, replace this whole function with a JWT-validated dependency
    that returns the same ``AuthContext`` shape.
    """
    if settings.env != "dev":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication not configured for this environment; chat disabled.",
        )
    if not x_user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-User-Id header (dev auth seam).",
        )
    normalized = _validate_uuid(x_user_id)
    return AuthContext(user_id=normalized, role="umkm")