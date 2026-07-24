"""POST /chat — single entrypoint to the agent.

Per-request flow:
  1. authenticate -> AuthContext (dev-only seam today)
  2. assert UMKM role
  3. rate-limit per user_id (in-memory token bucket)
  4. borrow an async DB session (always — transaction tools need it)
  5. run the agent
  6. emit an audit log line (TODO: write to audit_log table — see AGENTS.md)
"""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.schemas import ChatRequest, ChatTurnResult
from app.services.agent import Agent, AgentDependencies
from app.services.llm import get_llm
from app.services.scoping import AuthContext, auth_dep
from app.services.transactions import get_sessionmaker

log = get_logger("api")

router = APIRouter()

# ── rate limiting (in-memory, per-user token bucket) ─────────
# Keyed by X-User-Id header (not IP — credit-score chatbots are
# tempting targets for gaming). Fail-open if slowapi is not installed.
# This is a simple sliding-window counter, NOT slowapi's decorator,
# because slowapi's @limiter.limit() decorator breaks FastAPI's body
# parameter introspection (the wrapper hides the original signature,
# causing 422 "Field required" on the ChatRequest body).

_rate_buckets: Dict[str, List[float]] = defaultdict(list)


def _check_rate_limit(request: Request, settings: Settings = Depends(get_settings)) -> None:
    user_id = request.headers.get("X-User-Id", "")
    if not user_id:
        return
    now = time.monotonic()
    window = 60.0
    limit = settings.rate_limit_per_min
    bucket = _rate_buckets[user_id]
    _rate_buckets[user_id] = [t for t in bucket if now - t < window]
    if len(_rate_buckets[user_id]) >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: {limit} requests per minute.",
        )
    _rate_buckets[user_id].append(now)


@router.post("/chat", response_model=ChatTurnResult)
async def chat(
    body: ChatRequest,
    request: Request,
    auth: AuthContext = Depends(auth_dep),
    settings: Settings = Depends(get_settings),
    _rl: None = Depends(_check_rate_limit),
):
    # Only business owners (UMKM) may use the assistant.
    auth.assert_umkm()

    llm = get_llm(settings)
    sessionmaker = get_sessionmaker(settings)
    # `async with` guarantees the session closes even if connection
    # acquisition or the agent run raises. A session is always needed —
    # transaction tools query the DB regardless of score_provider.
    history = body.history[-settings.history_max_turns :] if body.history else []
    async with sessionmaker() as db:
        deps = AgentDependencies(settings=settings, llm=llm, auth=auth, db=db)
        agent = Agent(deps)
        result = await agent.run(body.question, history=history)

    # TODO: write to audit_log table (fire-and-forget background task).
    log.info(
        "audit user=%s action=chat_turn intent=%s tools=%s model_version=%s history_len=%d",
        auth.user_id, result.intent, result.tools_called, result.model_version, len(history),
    )

    return result
