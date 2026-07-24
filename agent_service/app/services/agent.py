"""LangGraph-style orchestrator for the agent service.

Nodes (mirror a LangGraph StateGraph — kept as explicit async methods so
the graph is unit-testable node-by-node and the LLM is pluggable):

  START -> classify_intent
  classify_intent -> off_topic_respond       (intent == off_topic)
  classify_intent -> general_respond         (intent == general)
  classify_intent -> tool_dispatch            (else)
  tool_dispatch -> synthesize
  synthesize -> strip_markdown -> (inject_disclaimer)  (disclaimer skipped for off_topic/general)
  inject_disclaimer -> validate
  validate -> END                            (ok, or attempts exhausted)
  validate -> synthesize                     (fail, attempts remain; tightened prompt)

Why hand-rolled nodes instead of pulling in langgraph at import-time:
the graph is linear, the LLM is the only side-effecting node, and baking
the LLM behind a thin protocol lets every node be unit-tested with a
fake LLM (no API key, no network). The node signatures map 1:1 onto a
langgraph StateGraph if/when you want rich features (streaming, branching
on more intents, multi-turn memory).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.logging import get_logger
from app.models.schemas import (
    AgentState,
    ChatMessage,
    ChatTurnResult,
    Intent,
    ScoreExplanationResult,
    ToolResult,
)
from app.services.guardrails import inject_disclaimer, strip_markdown, validate
from app.services.prompts import (
    DISCLAIMER,
    GENERAL_TEMPLATE,
    INTENT_CLASSIFIER_PROMPT,
    OFF_TOPIC_TEMPLATE,
    SYSTEM_PROMPT,
)
from app.services.scoping import AuthContext
from app.services.tools import transactions as txn_tools
from app.services.tools.score_explainer import (
    get_score_explanation_from_db,
    get_score_explanation_from_mock,
)

log = get_logger("agent")


class LLMLike(Protocol):
    """Minimal LLM surface the orchestrator depends on.

    Real impl: langchain BaseChatModel (``ainvoke(input=..., config=...) -> BaseMessage``).
    Fake impl in tests: an object exposing ``.ainvoke`` that returns an object
    with a ``.content`` attribute (or string).
    """

    async def ainvoke(self, input: list[Any], **kwargs: Any) -> Any: ...


def _content(response: Any) -> str:
    if isinstance(response, str):
        return response
    return getattr(response, "content", str(response))


# Intent keywords for a cheap rule-based pre-classifier. The LLM classifier
# runs second and overrides; this exists so even a weak DeepSeek Flash call
# cannot mis-route obvious cases (B5 mitigation).
_KEYWORDS: dict[Intent, tuple[str, ...]] = {
    "metrics": (
        "hari", "terbanyak", "rata-rata", "volume", "tren", "merchant",
        "amount", "average", "busiest", "day", "trend", "summary",
    ),
    "score": ("skor", "score", "acs", "kenapa", "mengapa", "why"),
    "improve": (
        "tingkatkan", "meningkat", "naikkan", "menaikkan", "perbaiki",
        "improve", "raise", "increase", "better", "how do i improve",
    ),
    "off_topic": (
        "hapus", "delete", "edit", "ubah", "lender", "peminjam", "pinjam",
        "repayment", "cicilan", "match", "pasangan", "lain", "other user",
    ),
    "general": (
        "halo", "hai", "hi", "hello", "selamat", "pagi", "siang", "sore",
        "malam", "apa kabar", "terima kasih", "makasih", "thanks",
        "thank you", "hey",
    ),
}

# Keyword -> tool dispatch table. Each entry is (trigger_keywords, tool_name).
# Tool functions are resolved via getattr(txn_tools, tool_name) at call time
# so monkeypatching in tests reaches them.
_TOOL_DISPATCH: list[tuple[tuple[str, ...], str]] = [
    (("hari", "day", "busiest", "terbanyak"), "get_busiest_day_of_week"),
    (("rata-rata", "average", "mean", "median"), "get_average_transaction_amount"),
    (("tren", "trend", "volume", "per bulan", "per minggu", "per hari"), "get_transaction_volume_trend"),
    (("merchant", "penjual"), "get_transaction_count_by_merchant"),
    (("fraud", "ditandai", "flagged", "penipuan"), "get_fraud_flag_rate"),
]

_SUMMARY_KEYWORDS: tuple[str, ...] = (
    "improve", "tingkatkan", "perbaiki", "summary", "ringkasan", "meningkat",
)


def _keyword_intent(question: str) -> Intent | None:
    low = question.lower()
    # off_topic takes precedence: edit/delete/loan/lender questions are out of scope
    # regardless of whether they also mention score/transactions.
    if any(k in low for k in _KEYWORDS["off_topic"]):
        return "off_topic"
    if any(k in low for k in _KEYWORDS["improve"]):
        return "improve"
    if any(k in low for k in _KEYWORDS["score"]):
        return "score"
    if any(k in low for k in _KEYWORDS["metrics"]):
        return "metrics"
    # general runs LAST so "halo, bagaimana cara meningkatkan skor?" still
    # routes to improve, not general.
    if any(k in low for k in _KEYWORDS["general"]):
        return "general"
    return None


@dataclass
class AgentDependencies:
    """Per-request injected deps. Keep the agent class itself stateless."""
    settings: Settings
    llm: LLMLike
    auth: AuthContext
    db: AsyncSession | None = None
    mock_score_fixtures: dict[str, dict[str, Any]] | None = None


class Agent:
    def __init__(self, deps: AgentDependencies) -> None:
        self.d = deps

    # ── node: classify_intent ──────────────────────────────────
    async def classify_intent(self, question: str) -> Intent:
        rule = _keyword_intent(question)
        if rule is not None:
            return rule
        try:
            response = await self.d.llm.ainvoke(
                [
                    {"role": "system", "content": "Classify the user's question. Reply one word only."},
                    {"role": "user", "content": INTENT_CLASSIFIER_PROMPT.format(question=question)},
                ]
            )
            label = _content(response).strip().lower().split()[0]
            for allowed in ("metrics", "score", "improve", "general", "off_topic"):
                if label.startswith(allowed):
                    return allowed  # type: ignore[return-value]
        except Exception as exc:  # noqa: BLE001 - classifier must never crash the turn
            log.warning("intent classifier failed: %s", exc)
        return "general"

    # ── node: tool_dispatch ────────────────────────────────────
    async def tool_dispatch(self, intent: Intent, question: str) -> list[ToolResult]:
        results: list[ToolResult] = []
        if intent in ("off_topic", "general"):
            return results

        if intent == "score" or intent == "improve":
            score_result = await self._call_score_explanation()
            if score_result is None:
                if intent == "score":
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Score service unavailable",
                    )
            else:
                results.append(score_result)

        if intent == "metrics" or intent == "improve":
            # For "improve" we also want a couple of summary metrics so the
            # advice is specific. For "metrics" we let a light rule pick which
            # tool(s) match the question text.
            results.extend(await self._pick_txn_tools(question))

        return results

    async def _call_score_explanation(self) -> ScoreExplanationResult | None:
        try:
            s = self.d.settings
            if s.score_provider == "mock":
                return await get_score_explanation_from_mock(
                    user_id=self.d.auth.user_id,
                    auth=self.d.auth,
                    mock_fixtures=self.d.mock_score_fixtures or {},
                )
            assert self.d.db is not None, "db session required for live score provider"
            return await get_score_explanation_from_db(
                user_id=self.d.auth.user_id,
                auth=self.d.auth,
                db=self.d.db,
                scores_table=s.scores_table,
            )
        except Exception as exc:
            log.warning("score explainer failed: %s", exc)
            return None

    async def _pick_txn_tools(self, question: str) -> list[ToolResult]:
        """Light rule-based tool selection; mirrors what a ToolNode would do.

        Keeps DeepSeek Flash off the multi-tool orchestration failure mode
        (per B5 caveat): the LLM does NOT pick which txn tool to call — the
        orchestrator does, driven by cheap keyword matching on the question.
        """
        # db is None only in mock-path tests where txn tools are monkeypatched.
        # In production, routes.py always provides a live AsyncSession.
        assert self.d.db is not None, "DB session required — routes.py should always provide one"
        low = question.lower()
        out: list[ToolResult] = []
        uid = self.d.auth.user_id
        tn = self.d.settings.transactions_table
        txn_type = self.d.settings.analytics_transaction_type

        def _kw(words: tuple[str, ...]) -> bool:
            return any(w in low for w in words)

        async def _try(coro):
            """Best-effort tool call: a failing txn tool must never abort the
            turn — we log and skip, so the agent still answers from whatever
            tools succeeded (esp. the score explainer)."""
            try:
                return await coro
            except Exception as exc:  # noqa: BLE001 - resilient dispatch
                log.warning("txn tool failed, skipping: %s", exc)
                return None

        for keywords, tool_name in _TOOL_DISPATCH:
            if _kw(keywords):
                tool_fn = getattr(txn_tools, tool_name)
                r = await _try(tool_fn(uid, self.d.auth, self.d.db, table_name=tn, transaction_type=txn_type))
                if r:
                    out.append(r)

        # Always include a summary for the "improve" path so advice is grounded.
        if not out or _kw(_SUMMARY_KEYWORDS):
            r = await _try(txn_tools.get_transaction_summary(uid, self.d.auth, self.d.db, table_name=tn, transaction_type=txn_type))
            if r:
                out.append(r)
        return out

    # ── node: synthesize ────────────────────────────────────────
    async def synthesize(
        self,
        question: str,
        intent: Intent,
        tool_results: list[ToolResult],
        tightened: bool,
        history: list[ChatMessage] | None = None,
    ) -> str:
        if intent == "off_topic":
            return OFF_TOPIC_TEMPLATE
        if intent == "general":
            return GENERAL_TEMPLATE

        context_block = self._render_tool_context(tool_results)
        extra = (
            "\n\nIMPORTANT: A previous attempt violated the safety rules. Be strict — "
            "only reference features present above, never give numeric guarantees."
            if tightened
            else ""
        )
        user_prompt = (
            f"User question: {question}\n\n"
            f"Tool results (JSON, authoritative — do not invent beyond these):\n{context_block}"
            f"{extra}"
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend({"role": m.role, "content": m.content} for m in history)
        messages.append({"role": "user", "content": user_prompt})
        response = await self.d.llm.ainvoke(messages)
        return _content(response)

    def _render_tool_context(self, tool_results: list[ToolResult]) -> str:
        blocks: list[str] = []
        for tr in tool_results:
            data = tr.model_dump(mode="json")
            blocks.append(json.dumps(data, default=str, ensure_ascii=False, indent=2))
        return "\n\n".join(blocks) if blocks else "(no tool results)"

    # ── orchestrator entry ──────────────────────────────────────
    async def run(self, question: str, history: list[ChatMessage] | None = None) -> ChatTurnResult:
        state = AgentState(question=question, user_id=self.d.auth.user_id)

        intent = await self.classify_intent(question)
        state.intent = intent
        log.info("turn intent=%s user=%s", intent, self.d.auth.user_id)

        tool_results = await self.tool_dispatch(intent, question)
        state.tool_results = tool_results

        answer = await self.synthesize(question, intent, tool_results, tightened=False, history=history)
        answer = strip_markdown(answer)
        if intent not in ("off_topic", "general"):
            answer = inject_disclaimer(answer)

        # validate + regenerate
        guard = validate(intent, answer, tool_results)
        attempt = 0
        while not guard.ok and attempt < self.d.settings.max_regen_attempts:
            attempt += 1
            log.warning("guardrail fail (%s) attempt=%d — regenerating", guard.reason, attempt)
            answer = await self.synthesize(question, intent, tool_results, tightened=True, history=history)
            answer = strip_markdown(answer)
            if intent not in ("off_topic", "general"):
                answer = inject_disclaimer(answer)
            state.last_guardrail_reason = guard.reason
            guard = validate(intent, answer, tool_results)
            if guard.ok:
                break

        if not guard.ok:
            # Safe fallback rather than ship a rule-violating answer.
            if intent == "off_topic":
                answer = OFF_TOPIC_TEMPLATE
            elif intent == "general":
                answer = GENERAL_TEMPLATE
            else:
                answer = (
                    "Maaf, saya tidak dapat menyusun jawaban yang memenuhi pedoman keamanan. "
                    "Silakan coba pertanyaan yang lebih spesifik tentang transaksi atau skor ACS Anda.\n\n"
                    + DISCLAIMER
                )

        state.answer = answer
        return self._to_result(state, answer, tool_results)

    def _to_result(
        self, state: AgentState, answer: str, tool_results: list[ToolResult]
    ) -> ChatTurnResult:
        model_version: str | None = None
        score_as_of = None
        for tr in tool_results:
            if isinstance(tr, ScoreExplanationResult):
                model_version = tr.model_version
                score_as_of = tr.as_of
        structured: dict[str, Any] = {}
        for tr in tool_results:
            structured[tr.tool] = tr.model_dump(mode="json")
        return ChatTurnResult(
            answer=answer,
            intent=state.intent or "off_topic",
            tools_called=[tr.tool for tr in tool_results],
            model_version=model_version,
            score_as_of=score_as_of,
            structured=structured,
        )