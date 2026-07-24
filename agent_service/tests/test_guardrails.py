"""Guardrail tests — validation logic with no LLM and no DB.

Covers:
  * off-topic template is accepted.
  * disclaimer presence is required (R3).
  * numeric guarantees are rejected (R2).
  * advisory sentences about non-actionable features are rejected (R4).
  * good answers with natural phrasing pass (R1 removed).
"""
from __future__ import annotations

from datetime import datetime, timezone

from app.models.schemas import ScoreExplanationResult
from app.services.guardrails import inject_disclaimer, strip_markdown, validate
from app.services.prompts import DISCLAIMER, GENERAL_TEMPLATE, OFF_TOPIC_TEMPLATE
from app.services.tools.score_explainer import parse_shape_a, split_contributions
from tests.factories import SHAP_BLOB_A


def _score_result(blob: dict) -> ScoreExplanationResult:
    contributions = parse_shape_a(blob)
    helping, hurting = split_contributions(contributions)
    return ScoreExplanationResult(
        tool="get_score_explanation",
        user_id="user-A",
        acs_score=78.0,
        as_of=datetime(2026, 7, 12, 3, 0, 0, tzinfo=timezone.utc),
        model_version="0.1.0-mock",
        top_helping=helping,
        top_hurting=hurting,
        base_value=None,
    )


def test_off_topic_template_passes():
    res = validate("off_topic", OFF_TOPIC_TEMPLATE, [])
    assert res.ok


def test_off_topic_without_template_fails():
    res = validate("off_topic", "maaf tidak bisa", [])
    assert not res.ok


def test_missing_disclaimer_is_rejected():
    result = _score_result(SHAP_BLOB_A)
    answer = "Menaikkan frekuensi transaksi Anda dapat membantu skor."
    res = validate("score", answer, [result])
    assert not res.ok
    assert "disclaimer" in (res.reason or "")


def test_numeric_guarantee_is_rejected():
    result = _score_result(SHAP_BLOB_A)
    answer = (
        "Menaikkan jumlah transaksi 30 hari dapat membantu skor.\n\n" + DISCLAIMER
    )
    # inject a forbidden guarantee phrase
    bad = answer + " Skor Anda akan naik sebesar 12 poin."
    res = validate("score", bad, [result])
    assert not res.ok
    assert "numeric" in (res.reason or "")


def test_advisory_about_non_actionable_feature_is_rejected():
    result = _score_result(SHAP_BLOB_A)
    # "lama riwayat transaksi" (tenure_months) is non-actionable per feature_map.
    answer = (
        "Sebaiknya cepat perpanjang lama riwayat transaksi Anda. "
        "Lakukan pembayaran lebih sering untuk menambah lama.\n\n" + DISCLAIMER
    )
    res = validate("improve", answer, [result])
    assert not res.ok
    assert "non-actionable" in (res.reason or "")


def test_good_answer_with_natural_phrasing_passes():
    result = _score_result(SHAP_BLOB_A)
    # Natural Indonesian rephrasing — R1 would have rejected this (no exact
    # friendly_name match), but R1 is disabled. R4 passes (no non-actionable
    # features mentioned in advisory sentences).
    answer = (
        "Skor ACS Anda 78. Faktor yang membantu: volume transaksi Anda tinggi. "
        "Faktor yang menarik turun: ada transaksi ditandai. "
        "Sebaiknya kurangi transaksi yang ditandai dan pertahankan "
        "pendapatan yang sudah baik.\n\n" + DISCLAIMER
    )
    res = validate("improve", answer, [result])
    assert res.ok, res.reason


def test_inject_disclaimer_is_idempotent():
    base = "Jawaban tanpa disclaimer."
    once = inject_disclaimer(base)
    twice = inject_disclaimer(once)
    assert once.endswith(DISCLAIMER)
    assert once == twice


def test_general_template_passes():
    res = validate("general", GENERAL_TEMPLATE, [])
    assert res.ok


def test_general_without_template_fails():
    res = validate("general", "ya halo", [])
    assert not res.ok


def test_strip_markdown_removes_bold_italic_code_headers_lists():
    raw = (
        "## Ringkasan\n\n"
        "Hari **terbanyak** adalah *Sabtu* dengan `18` transaksi:\n"
        "- puncak pagi\n"
        "* siang\n"
        "1. total\n\n"
        "Lihat [detail](http://x).\n"
        "> catatan"
    )
    out = strip_markdown(raw)
    assert "**" not in out
    assert "*" not in out
    assert "`" not in out
    assert "#" not in out
    assert "[detail]" not in out
    assert "\n- " not in out
    assert "1. total" not in out
    assert "> catatan" not in out
    assert "terbanyak" in out
    assert "Sabtu" in out
    assert "detail" in out


def test_strip_markdown_preserves_single_underscore():
    raw = "Faktor: total_income_proxy dan avg_ticket_size tinggi."
    out = strip_markdown(raw)
    assert out == raw