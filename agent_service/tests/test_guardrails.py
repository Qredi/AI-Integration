"""Guardrail tests — validation logic with no LLM and no DB.

Covers:
  * off-topic template is accepted.
  * disclaimer presence is required (R3).
  * numeric guarantees are rejected (R2).
  * advisory sentences must reference a tool-returned feature (R1).
  * advisory sentences about non-actionable features are rejected (R4).
"""
from __future__ import annotations

from datetime import datetime, timezone

from app.models.schemas import ScoreExplanationResult
from app.services.guardrails import inject_disclaimer, validate
from app.services.prompts import DISCLAIMER, OFF_TOPIC_TEMPLATE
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


def test_advisory_referencing_unknown_feature_is_rejected():
    result = _score_result(SHAP_BLOB_A)
    # "rasio pelanggan kembali" is NOT in the tool output.
    answer = (
        "Sebaiknya tingkatkan rasio pelanggan kembali agar lebih stabil. "
        "Ini akan membantu skor Anda.\n\n" + DISCLAIMER
    )
    res = validate("improve", answer, [result])
    assert not res.ok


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


def test_good_answer_referencing_actionable_feature_passes():
    result = _score_result(SHAP_BLOB_A)
    answer = (
        "Skor ACS Anda 78. Faktor yang membantu: total pendapatan. "
        "Faktor yang menarik turun: tingkat transaksi ditandai. "
        "Sebaiknya turunkan tingkat transaksi ditandai dengan meninjau "
        "transaksi QRIS yang dipersengketakan.\n\n" + DISCLAIMER
    )
    res = validate("improve", answer, [result])
    assert res.ok, res.reason


def test_inject_disclaimer_is_idempotent():
    base = "Jawaban tanpa disclaimer."
    once = inject_disclaimer(base)
    twice = inject_disclaimer(once)
    assert once.endswith(DISCLAIMER)
    assert once == twice