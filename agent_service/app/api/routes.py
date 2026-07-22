"""POST /chat — single entrypoint to the agent.

Per-request flow:
  1. authenticate -> AuthContext (dev-only seam today)
  2. assert UMKM role
  3. rate-limit per user_id (slowapi token bucket)
  4. borrow an async DB session (always — transaction tools need it)
  5. run the agent
  6. emit an audit log line (TODO: write to audit_log table — see AGENTS.md)
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.schemas import ChatRequest, ChatTurnResult
from app.services.agent import Agent, AgentDependencies
from app.services.llm import get_llm
from app.services.scoping import AuthContext, auth_dep
from app.services.transactions import get_sessionmaker

log = get_logger("api")

router = APIRouter()

# ── rate limiting ────────────────────────────────────────────
# slowapi limiter, keyed by X-User-Id header (not IP — credit-score chatbots
# are tempting targets for gaming). Fail-open if slowapi is not installed,
# but warn loudly so the operator knows rate-limiting is OFF.
try:
    from slowapi import Limiter
    from slowapi.util import get_remote_address

    def _get_user_key(req: Request) -> str:
        return req.headers.get("X-User-Id") or get_remote_address(req)

    limiter = Limiter(key_func=_get_user_key)
except Exception as exc:  # pragma: no cover - optional dep
    limiter = None  # type: ignore[assignment]
    log.warning("slowapi unavailable; rate-limiting disabled (%s)", exc)


def _rate_limit():
    if limiter is not None:
        return limiter.limit(f"{get_settings().rate_limit_per_min}/minute")
    return lambda f: f


@router.post("/chat", response_model=ChatTurnResult)
@_rate_limit()
async def chat(
    body: ChatRequest,
    request: Request,
    auth: AuthContext = Depends(auth_dep),
    settings: Settings = Depends(get_settings),
):
    # Only business owners (UMKM) may use the assistant.
    auth.assert_umkm()

    llm = get_llm(settings)
    sessionmaker = get_sessionmaker(settings)
    # `async with` guarantees the session closes even if connection
    # acquisition or the agent run raises. A session is always needed —
    # transaction tools query the DB regardless of score_provider.
    async with sessionmaker() as db:
        deps = AgentDependencies(settings=settings, llm=llm, auth=auth, db=db)
        agent = Agent(deps)
        result = await agent.run(body.question)

    # TODO: write to audit_log table (fire-and-forget background task).
    log.info(
        "audit user=%s action=chat_turn intent=%s tools=%s model_version=%s",
        auth.user_id, result.intent, result.tools_called, result.model_version,
    )

    return result