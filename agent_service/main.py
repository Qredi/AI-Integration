"""FastAPI app entrypoint for the agent service."""
from __future__ import annotations

import os
import sys

# Make the shared contract package (AI-Integration/shared) importable.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI  # noqa: E402

from app.api.routes import router, limiter  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402

log = get_logger()


def create_app() -> FastAPI:
    configure_logging("INFO")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from app.services.transactions import verify_db_timezone

        await verify_db_timezone(get_settings())
        yield

    app = FastAPI(title="Qredi Agent Service", version="0.1.0", lifespan=lifespan)
    if limiter is not None:
        from slowapi import _rate_limit_exceeded_handler
        from slowapi.errors import RateLimitExceeded

        app.state.limiter = limiter
        app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)