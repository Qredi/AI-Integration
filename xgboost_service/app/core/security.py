# app/core/security.py (or wherever xgboost_service keeps deps)
from fastapi import Header, HTTPException, status

from app.core.config import settings


def verify_internal_service_token(authorization: str = Header(...)) -> None:
    """
    Guards internal-only endpoints so only the main backend (which knows
    INTERNAL_SERVICE_TOKEN) can call them — this service has no public
    port mapping, but this stops anything else on app-net from calling it too.
    """
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or token != settings.INTERNAL_SERVICE_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing internal service token",
        )