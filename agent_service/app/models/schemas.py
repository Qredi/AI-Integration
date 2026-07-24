"""Pydantic I/O types for the agent service.

Every tool returns one of these structured types (never raw rows). The LLM
consumes a stable, type-checked shape; the front-end can render charts from
the same objects.

All ``user_id`` fields are the *scoping* key — produced by the auth seam
``app.services.scoping.AuthContext`` and injected into every tool. Tools
MUST assert ``auth.user_id == user_id`` before querying.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# ── Intent classification ────────────────────────────────────
Intent = Literal["metrics", "score", "improve", "general", "off_topic"]


# ── Transaction-metrics tool outputs ─────────────────────────
class ToolResult(BaseModel):
    """Base marker; tool outputs inherit so the agent can identify them."""
    tool: str
    user_id: str


class BusiestDayResult(ToolResult):
    day_of_week: str
    transaction_count: int
    share_of_total: float = Field(ge=0.0, le=1.0)


class VolumeTrendResult(ToolResult):
    granularity: Literal["day", "week"]
    points: list[tuple[datetime, int]] = Field(default_factory=list)


class AverageAmountResult(ToolResult):
    mean: float
    median: float
    p90: float
    count: int


class MerchantBreakdownResult(ToolResult):
    top_merchants: list[tuple[str, int]] = Field(default_factory=list)
    total_count: int = 0


class FraudRateResult(ToolResult):
    rate_30d: float = Field(ge=0.0, le=1.0)
    rate_90d: float = Field(ge=0.0, le=1.0)


class TransactionSummaryResult(ToolResult):
    total_count: int
    total_volume_idr: float
    mean_amount: float
    median_amount: float
    p90_amount: float
    first_txn_at: datetime
    last_txn_at: datetime
    distinct_merchants: int


# ── Score explainer tool output ──────────────────────────────
class ShapContribution(BaseModel):
    feature: str
    value: float | None = None
    shap: float
    is_actionable: bool = False
    friendly_name: str = ""
    suggestion_hint: str | None = None


class ScoreExplanationResult(ToolResult):
    acs_score: float = Field(ge=0.0, le=100.0)
    as_of: datetime
    model_version: str
    top_helping: list[ShapContribution]
    top_hurting: list[ShapContribution]
    base_value: float | None = None


# ── Chat history (frontend-managed conversational context) ───
class ChatMessage(BaseModel):
    """One turn of prior conversation, sent by the frontend.

    The frontend owns the message list (no server-side session storage) and
    sends the last N turns with every request. ``role`` is restricted to
    ``user``/``assistant`` — never ``system`` — so a client cannot inject or
    override the code-controlled system prompt.
    """

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def _strip(self) -> ChatMessage:
        self.content = self.content.strip()
        return self


# ── Request / Response ────────────────────────────────────────
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatTurnResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    answer: str
    intent: Intent
    tools_called: list[str] = Field(default_factory=list)
    model_version: str | None = None
    score_as_of: datetime | None = None
    structured: dict = Field(default_factory=dict)


# ── Agent-internal state (LangGraph state) ───────────────────
class AgentState(BaseModel):
    """Mutable graph state passed between nodes."""
    question: str
    user_id: str
    intent: Intent | None = None
    tool_results: list[ToolResult] = Field(default_factory=list)
    answer: str = ""
    attempt: int = 0
    last_guardrail_reason: str | None = None