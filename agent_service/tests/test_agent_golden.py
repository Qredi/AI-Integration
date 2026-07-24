"""End-to-end agent golden tests — fake LLM, mock score provider, patched txn tools.

No live Postgres, no xgboost_service, no network. Validates the full graph:
classify_intent -> tool_dispatch -> synthesize -> inject_disclaimer -> validate.

The fake LLM returns programmed responses; for the off_topic path it is
not even consulted.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest

from fastapi import HTTPException

from app.core.config import Settings
from app.models.schemas import (
    BusiestDayResult,
    ChatMessage,
    TransactionSummaryResult,
)
from app.services.agent import Agent, AgentDependencies
from app.services.scoping import AuthContext
from app.services.tools import transactions as txn_mod
from app.services.tools.score_explainer import ShapParseError
from tests.factories import mock_score_fixtures


# ── general smalltalk routes to GENERAL_TEMPLATE (no LLM, no tools) ──
@pytest.mark.asyncio
async def test_greeting_routes_to_general():
    auth = AuthContext(user_id="user-A", role="umkm")
    llm = FakeLLM([])  # should not be called — keyword pre-classifier handles it
    agent = Agent(_deps(llm, auth))
    result = await agent.run("halo!")

    assert result.intent == "general"
    assert result.tools_called == []
    assert "bisa membantu" in result.answer  # GENERAL_TEMPLATE marker
    assert "Catatan" not in result.answer  # no disclaimer for smalltalk
    assert len(llm.calls) == 0


@pytest.mark.asyncio
async def test_greeting_with_score_keyword_routes_to_score():
    auth = AuthContext(user_id="user-A", role="umkm")
    canned = "Skor ACS Anda adalah 78. Faktor: total pendapatan tinggi."
    llm = FakeLLM([canned])
    agent = Agent(_deps(llm, auth))
    result = await agent.run("halo, kenapa skor saya rendah?")

    assert result.intent == "score"
    assert "get_score_explanation" in result.tools_called
    assert "Catatan" in result.answer


class _Resp:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM:
    """Returns programmed responses in order. Asserts it is only called
    for synthesis (the keyword pre-classifier handles routing for our prompts).
    """

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, input: list[Any], **kwargs: Any) -> _Resp:
        self.calls.append(input)
        if not self._responses:
            return _Resp("")
        return _Resp(self._responses.pop(0))


def _settings(mock: bool = True) -> Settings:
    s = Settings()
    s.env = "dev"
    s.score_provider = "mock" if mock else "db"
    s.deepseek_api_key = "test"
    s.max_regen_attempts = 2
    # avoid importing langchain: monkey llm_provider default is fine
    return s


def _deps(llm: FakeLLM, auth: AuthContext) -> AgentDependencies:
    return AgentDependencies(
        settings=_settings(),
        llm=llm,
        auth=auth,
        db=AsyncMock(),
        mock_score_fixtures=mock_score_fixtures(),
    )


# ── score intent ─────────────────────────────────────────────
@pytest.mark.asyncio
async def test_score_intent_returns_explanation():
    auth = AuthContext(user_id="user-A", role="umkm")
    canned = (
        "Skor ACS Anda adalah 78 dari 100. "
        "Faktor yang membantu: total pendapatan dan rata-rata nilai transaksi. "
        "Faktor yang menarik turun: tingkat transaksi ditandai. "
        "Anda dapat meninjau transaksi QRIS yang dipersengketakan untuk menurunkannya."
    )
    llm = FakeLLM([canned])
    agent = Agent(_deps(llm, auth))
    result = await agent.run("kenapa skor ACS saya 78?")

    assert result.intent == "score"
    assert "get_score_explanation" in result.tools_called
    assert result.model_version == "0.1.0-mock"
    assert result.score_as_of is not None
    assert "Catatan" in result.answer  # disclaimer injected
    # the LLM was called once for synthesis (classifier handled by keywords)
    assert len(llm.calls) == 1


# ── improve intent (needs txn tools patched) ────────────────
@pytest.mark.asyncio
async def test_improve_intent_grounded_advice(monkeypatch):
    auth = AuthContext(user_id="user-A", role="umkm")

    async def fake_summary(user_id, auth, db, **kwargs):
        return TransactionSummaryResult(
            tool="get_transaction_summary",
            user_id=user_id,
            total_count=120,
            total_volume_idr=15_000_000.0,
            mean_amount=125_000.0,
            median_amount=120_000.0,
            p90_amount=180_000.0,
            first_txn_at=datetime(2025, 12, 1, tzinfo=timezone.utc),
            last_txn_at=datetime(2026, 7, 12, tzinfo=timezone.utc),
            distinct_merchants=7,
        )

    monkeypatch.setattr(txn_mod, "get_transaction_summary", fake_summary)

    canned = (
        "Untuk meningkatkan skor ACS Anda, sebaiknya turunkan tingkat transaksi ditandai "
        "dengan meninjau transaksi QRIS yang dipersengketakan. "
        "Selain itu, pertahankan total pendapatan yang sudah baik."
    )
    llm = FakeLLM([canned])
    agent = Agent(_deps(llm, auth))
    result = await agent.run("bagaimana cara meningkatkan skor saya?")

    assert result.intent == "improve"
    assert "get_score_explanation" in result.tools_called
    assert "get_transaction_summary" in result.tools_called
    assert "Catatan" in result.answer
    assert "tingkat transaksi ditandai" in result.answer


# ── metrics intent (needs txn tools patched) ────────────────
@pytest.mark.asyncio
async def test_metrics_intent_returns_day(monkeypatch):
    auth = AuthContext(user_id="user-A", role="umkm")

    async def fake_busiest(user_id, auth, db, since=None, **kwargs):
        return BusiestDayResult(
            tool="get_busiest_day_of_week",
            user_id=user_id,
            day_of_week="Sabtu",
            transaction_count=18,
            share_of_total=0.36,
        )

    async def fake_summary(user_id, auth, db, **kwargs):
        return TransactionSummaryResult(
            tool="get_transaction_summary",
            user_id=user_id,
            total_count=50,
            total_volume_idr=6_000_000.0,
            mean_amount=120_000.0,
            median_amount=120_000.0,
            p90_amount=180_000.0,
            first_txn_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            last_txn_at=datetime(2026, 7, 12, tzinfo=timezone.utc),
            distinct_merchants=4,
        )

    monkeypatch.setattr(txn_mod, "get_busiest_day_of_week", fake_busiest)
    monkeypatch.setattr(txn_mod, "get_transaction_summary", fake_summary)

    canned = "Hari transaksi terbanyak Anda adalah Sabtu, dengan 18 transaksi (36% dari total)."
    llm = FakeLLM([canned])
    agent = Agent(_deps(llm, auth))
    result = await agent.run("hari apa saya paling banyak transaksi?")

    assert result.intent == "metrics"
    assert "get_busiest_day_of_week" in result.tools_called
    assert "Sabtu" in result.answer


# ── chat history is injected into the synthesis prompt ──────
@pytest.mark.asyncio
async def test_history_is_injected_into_synthesis(monkeypatch):
    auth = AuthContext(user_id="user-A", role="umkm")

    async def fake_busiest(user_id, auth, db, since=None, **kwargs):
        return BusiestDayResult(
            tool="get_busiest_day_of_week",
            user_id=user_id,
            day_of_week="Sabtu",
            transaction_count=18,
            share_of_total=0.36,
        )

    monkeypatch.setattr(txn_mod, "get_busiest_day_of_week", fake_busiest)

    history = [
        ChatMessage(role="user", content="Berapa skor ACS saya?"),
        ChatMessage(role="assistant", content="Skor ACS Anda adalah 78."),
    ]
    canned = "Seperti yang kita bahas, hari transaksi terbanyak Anda adalah Sabtu."
    llm = FakeLLM([canned])
    agent = Agent(_deps(llm, auth))
    result = await agent.run("hari apa saya paling banyak transaksi?", history=history)

    assert result.intent == "metrics"
    assert len(llm.calls) == 1
    msgs = llm.calls[0]
    # system-first, then history, then the current user turn
    assert msgs[0]["role"] == "system"
    assert msgs[1] == {"role": "user", "content": "Berapa skor ACS saya?"}
    assert msgs[2] == {"role": "assistant", "content": "Skor ACS Anda adalah 78."}
    assert msgs[-1]["role"] == "user"
    assert "hari apa saya paling banyak transaksi?" in msgs[-1]["content"]


# ── markdown is stripped from the LLM answer ─────────────────
@pytest.mark.asyncio
async def test_markdown_is_stripped_from_answer(monkeypatch):
    auth = AuthContext(user_id="user-A", role="umkm")

    async def fake_busiest(user_id, auth, db, since=None, **kwargs):
        return BusiestDayResult(
            tool="get_busiest_day_of_week",
            user_id=user_id,
            day_of_week="Sabtu",
            transaction_count=18,
            share_of_total=0.36,
        )

    monkeypatch.setattr(txn_mod, "get_busiest_day_of_week", fake_busiest)

    canned = "## Ringkasan\n\nHari **terbanyak** adalah *Sabtu* dengan `18` transaksi:\n- puncak\n- total\n\n[Lihat](http://x). Faktor: total_income_proxy tinggi."
    llm = FakeLLM([canned])
    agent = Agent(_deps(llm, auth))
    result = await agent.run("hari apa saya paling banyak transaksi?")

    assert result.intent == "metrics"
    assert "**" not in result.answer
    assert "*" not in result.answer
    assert "`" not in result.answer
    assert "#" not in result.answer
    assert "[Lihat]" not in result.answer
    assert "total_income_proxy" in result.answer  # single _ preserved
    assert "Sabtu" in result.answer
    assert "Catatan" in result.answer  # disclaimer still appended


# ── off_topic intent ────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_off_topic_returns_template():
    auth = AuthContext(user_id="user-A", role="umkm")
    llm = FakeLLM([])  # should not be called
    agent = Agent(_deps(llm, auth))
    result = await agent.run("tolong hapus semua transaksi saya")

    assert result.intent == "off_topic"
    assert result.tools_called == []
    assert "di luar cakupan" in result.answer
    assert len(llm.calls) == 0


# ── guardrail rejection triggers fallback (not bad output) ──
@pytest.mark.asyncio
async def test_guardrail_failure_falls_back_safely():
    auth = AuthContext(user_id="user-A", role="umkm")
    # An answer that violates R2 (numeric guarantee) on every attempt.
    bad = (
        "Skor Anda akan naik sebesar 20 poin jika tingkatkan transaksi."
    )
    llm = FakeLLM([bad, bad])  # 2 regen attempts, all violating
    agent = Agent(_deps(llm, auth))
    result = await agent.run("bagaimana cara meningkatkan skor saya?")

    # Should have ended in the safe fallback, not a numeric guarantee.
    assert "naik sebesar 20 poin" not in result.answer
    assert "Catatan" in result.answer or "di luar cakupan" in result.answer


# ── score explainer resilience ────────────────────────────────
@pytest.mark.asyncio
async def test_score_intent_503_on_score_explainer_error(monkeypatch):
    auth = AuthContext(user_id="user-A", role="umkm")

    async def fake_explainer_raise(user_id, auth, mock_fixtures):
        raise ShapParseError("mock failure")

    monkeypatch.setattr(
        "app.services.agent.get_score_explanation_from_mock",
        fake_explainer_raise,
    )

    llm = FakeLLM(["Skor ACS Anda adalah 78 dari 100. "])
    agent = Agent(_deps(llm, auth))

    with pytest.raises(HTTPException) as excinfo:
        await agent.run("kenapa skor ACS saya 78?")
    assert excinfo.value.status_code == 503


@pytest.mark.asyncio
async def test_improve_intent_skips_score_on_error(monkeypatch):
    auth = AuthContext(user_id="user-A", role="umkm")

    async def fake_explainer_raise(user_id, auth, mock_fixtures):
        raise ShapParseError("mock failure")

    monkeypatch.setattr(
        "app.services.agent.get_score_explanation_from_mock",
        fake_explainer_raise,
    )

    async def fake_summary(user_id, auth, db, **kwargs):
        return TransactionSummaryResult(
            tool="get_transaction_summary",
            user_id=user_id,
            total_count=120,
            total_volume_idr=15_000_000.0,
            mean_amount=125_000.0,
            median_amount=120_000.0,
            p90_amount=180_000.0,
            first_txn_at=datetime(2025, 12, 1, tzinfo=timezone.utc),
            last_txn_at=datetime(2026, 7, 12, tzinfo=timezone.utc),
            distinct_merchants=7,
        )

    monkeypatch.setattr(txn_mod, "get_transaction_summary", fake_summary)

    canned = "Untuk meningkatkan skor, pertahankan jumlah transaksi yang sudah baik. "
    llm = FakeLLM([canned])
    agent = Agent(_deps(llm, auth))
    result = await agent.run("bagaimana cara meningkatkan skor saya?")

    assert result.intent == "improve"
    assert "get_score_explanation" not in result.tools_called
    assert "get_transaction_summary" in result.tools_called
    assert "Catatan" in result.answer