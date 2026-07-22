"""Score-explainer tool tests — adapter + mock provider path.

These run with NO live Postgres and NO xgboost_service. They cover:
  * Shape-A adapter parses parallel arrays correctly.
  * Length mismatch raises loudly (LE3).
  * Wrong score_direction raises loudly (contract sign convention).
  * Top-helping / top-hurting split is correct.
  * feature_map enrichment (is_actionable, friendly_name) is applied.
  * Mock provider returns a ScoreExplanationResult.
  * Cross-user access is denied (PermissionError).
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi import HTTPException

from app.models.schemas import ScoreExplanationResult
from app.services.scoping import AuthContext
from app.services.tools.score_explainer import (
    ShapParseError,
    _parse_blob,
    get_score_explanation_from_mock,
    parse_shape_a,
    parse_xgboost_drivers,
    split_contributions,
)
from tests.factories import (
    SHAP_BLOB_A,
    SHAP_BLOB_BAD_DIR,
    SHAP_BLOB_BAD_LEN,
    SHAP_BLOB_B,
    SHAP_BLOB_XGBOOST_LIST,
    mock_score_fixtures,
)


def test_parse_shape_a_enriches_every_feature():
    contributions = parse_shape_a(SHAP_BLOB_A)
    assert len(contributions) == 6
    by_feat = {c.feature: c for c in contributions}
    # actionable example
    assert by_feat["total_income_proxy"].is_actionable is True
    assert by_feat["total_income_proxy"].friendly_name == "total pendapatan"
    assert by_feat["total_income_proxy"].suggestion_hint is not None
    # non-actionable example
    assert by_feat["tenure_months"].is_actionable is False
    assert by_feat["tenure_months"].suggestion_hint is None
    # sign preserved
    assert by_feat["fraud_flag_rate"].shap == 2.10


def test_parse_shape_a_rejects_length_mismatch():
    with pytest.raises(ShapParseError):
        parse_shape_a(SHAP_BLOB_BAD_LEN)


def test_parse_shape_a_rejects_wrong_score_direction():
    with pytest.raises(ShapParseError):
        parse_shape_a(SHAP_BLOB_BAD_DIR)


def test_split_contributions_orders_helping_and_hurting():
    contributions = parse_shape_a(SHAP_BLOB_A)
    helping, hurting = split_contributions(contributions)
    # helping: all shap<0, sorted asc (most negative first)
    assert all(c.shap < 0 for c in helping)
    assert helping[0].shap == pytest.approx(-2.40)
    # hurting: all shap>0, sorted desc (most positive first)
    assert all(c.shap > 0 for c in hurting)
    assert hurting[0].shap == pytest.approx(2.10)


@pytest.mark.asyncio
async def test_mock_provider_returns_explanation():
    auth = AuthContext(user_id="user-A", role="umkm")
    result = await get_score_explanation_from_mock(
        user_id="user-A", auth=auth, mock_fixtures=mock_score_fixtures()
    )
    assert isinstance(result, ScoreExplanationResult)
    assert result.acs_score == 78.0
    assert result.model_version == "0.1.0-mock"
    assert result.as_of == datetime(2026, 7, 12, 3, 0, 0, tzinfo=timezone.utc)
    # fraud_flag_rate should be in top_hurting (most positive shap = worst)
    assert any(c.feature == "fraud_flag_rate" for c in result.top_hurting)
    # total_income_proxy should be in top_helping (most negative shap = best)
    assert any(c.feature == "total_income_proxy" for c in result.top_helping)


@pytest.mark.asyncio
async def test_mock_provider_denies_cross_user_access():
    auth = AuthContext(user_id="user-A", role="umkm")
    # Asking about user-B while authenticated as user-A must raise.
    with pytest.raises(HTTPException) as excinfo:
        await get_score_explanation_from_mock(
            user_id="user-B", auth=auth, mock_fixtures=mock_score_fixtures()
        )
    assert excinfo.value.status_code == 403


@pytest.mark.asyncio
async def test_mock_provider_raises_on_missing_fixture():
    auth = AuthContext(user_id="nobody", role="umkm")
    with pytest.raises(ShapParseError):
        await get_score_explanation_from_mock(
            user_id="nobody", auth=auth, mock_fixtures=mock_score_fixtures()
        )


def test_feature_b_user_has_inverted_hurting():
    """sanity: user-B's top_hurting includes fraud + low volume, none helping-positive dominant."""
    contributions = parse_shape_a(SHAP_BLOB_B)
    helping, hurting = split_contributions(contributions)
    assert all(c.shap > 0 for c in hurting)
    assert hurting[0].feature == "fraud_flag_rate"
    # helping for user-B is only refund_rate (the small negative shap)
    assert len(helping) == 1 and helping[0].feature == "refund_rate"


# ── xgboost list-of-objects format tests ──────────────────────
def test_parse_xgboost_drivers_enriches_features():
    contributions = parse_xgboost_drivers(SHAP_BLOB_XGBOOST_LIST)
    assert len(contributions) == 6
    by_feat = {c.feature: c for c in contributions}
    assert by_feat["total_income_proxy"].is_actionable is True
    assert by_feat["total_income_proxy"].friendly_name == "total pendapatan"
    assert by_feat["total_income_proxy"].shap == pytest.approx(-2.40)
    assert by_feat["total_income_proxy"].value == pytest.approx(5500000.0)
    assert by_feat["tenure_months"].is_actionable is False
    assert by_feat["fraud_flag_rate"].shap == pytest.approx(2.10)
    assert by_feat["fraud_flag_rate"].value == pytest.approx(0.05)


def test_parse_xgboost_drivers_rejects_non_list():
    with pytest.raises(ShapParseError):
        parse_xgboost_drivers({"feature": "x"})


def test_parse_blob_detects_top_drivers_wrapper():
    blob = {"top_drivers": SHAP_BLOB_XGBOOST_LIST}
    contributions, base_value = _parse_blob(blob)
    assert len(contributions) == 6
    assert base_value is None
    assert contributions[0].feature == "total_income_proxy"


def test_parse_blob_handles_bare_list():
    contributions, base_value = _parse_blob(SHAP_BLOB_XGBOOST_LIST)
    assert len(contributions) == 6
    assert base_value is None


@pytest.mark.asyncio
async def test_mock_provider_returns_explanation_for_list_format():
    auth = AuthContext(user_id="user-C", role="umkm")
    result = await get_score_explanation_from_mock(
        user_id="user-C", auth=auth, mock_fixtures=mock_score_fixtures()
    )
    assert isinstance(result, ScoreExplanationResult)
    assert result.acs_score == 78.0
    assert result.model_version == "v1_homecredit_bootstrap"
    assert any(c.feature == "fraud_flag_rate" for c in result.top_hurting)
    assert any(c.feature == "total_income_proxy" for c in result.top_helping)