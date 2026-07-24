"""Score explainer tool — reads ``scores`` row + parses SHAP JSON blob.

Contract (see shared/schemas.py):
  * shap_values JSON supports two shapes:
    - Shape A (parallel arrays): {features[], values[], shap[]}
    - xgboost list-of-objects: [{feature, shap_contribution, raw_value, direction}]
    - xgboost technical_explanation wrapper: {top_drivers: [...]}
  * sign convention: positive shap pushes probability-of-default UP
    (hurts the ACS score), negative shap pushes PD DOWN (helps the score).

This module:
  1. ``parse_shape_a`` adapts the shape-A JSON into ``list[ShapContribution]``;
     asserts equal-length arrays so a producer-side reorder / length
     mismatch fails loudly.
  2. ``parse_xgboost_drivers`` adapts the xgboost list-of-objects format.
  3. enriches each contribution with curated metadata from feature_map.py.
  4. splits into top_helping (shap < 0) and top_hurting (shap > 0).

When ``score_provider == "mock"`` the tool reads a canned fixture from
``tests/factories`` — used in unit tests so we never need the real
``scores`` table or a stub server.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.schemas import ScoreExplanationResult, ShapContribution
from app.services.feature_map import lookup
from app.services.scoping import AuthContext
from app.services.tools.transactions import _to_utc
from shared.schemas import ShapEnvelopeShapeA

log = get_logger("tools.score_explainer")

_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_table_name(name: str) -> None:
    if not _TABLE_NAME_RE.match(name):
        raise ValueError(f"invalid table name: {name!r}")


class ShapParseError(ValueError):
    """Raised when the SHAP shape does not match the contract."""


def parse_shape_a(blob: dict[str, Any]) -> list[ShapContribution]:
    """Adapt raw shape-A JSON blob -> list[ShapContribution], curated via feature_map."""
    try:
        env = ShapEnvelopeShapeA.model_validate(blob)
    except Exception as exc:
        raise ShapParseError(f"shap blob does not match shape-A contract: {exc}") from exc

    enriched: list[ShapContribution] = []
    for feature, value, shap in zip(env.features, env.values, env.shap):
        meta = lookup(feature)
        enriched.append(
            ShapContribution(
                feature=feature,
                value=value,
                shap=float(shap),
                is_actionable=meta.is_actionable,
                friendly_name=meta.friendly_name,
                suggestion_hint=meta.suggestion_hint,
            )
        )
    return enriched


def parse_xgboost_drivers(drivers: list[dict[str, Any]]) -> list[ShapContribution]:
    """Adapt xgboost list-of-objects SHAP format into ``list[ShapContribution]``.

    The xgboost_service produces SHAP output as a list of driver objects:
      ``[{"feature":..., "shap_contribution":..., "direction":..., "raw_value":...}]``

    This is enriched with curated metadata from ``feature_map.py`` — same as
    ``parse_shape_a``, just a different input format.
    """
    if not isinstance(drivers, list):
        raise ShapParseError(f"xgboost drivers must be a list, got {type(drivers).__name__}")

    enriched: list[ShapContribution] = []
    for d in drivers:
        if not isinstance(d, dict):
            raise ShapParseError(f"xgboost driver entry must be a dict, got {type(d).__name__}")
        feature = d.get("feature", "")
        if not feature:
            raise ShapParseError("xgboost driver entry missing 'feature' field")
        shap_val = d.get("shap_contribution")
        if shap_val is None:
            raise ShapParseError(f"xgboost driver entry missing 'shap_contribution' for feature {feature!r}")
        raw_val = d.get("raw_value")
        meta = lookup(feature)
        enriched.append(
            ShapContribution(
                feature=feature,
                value=float(raw_val) if raw_val is not None else None,
                shap=float(shap_val),
                is_actionable=meta.is_actionable,
                friendly_name=meta.friendly_name,
                suggestion_hint=meta.suggestion_hint,
            )
        )
    return enriched


def split_contributions(
    contributions: list[ShapContribution],
    base_value: float | None = None,
) -> tuple[list[ShapContribution], list[ShapContribution]]:
    """Top-5 helping (shap<0 = decreases PD, good) and top-5 hurting (shap>0 = increases PD, bad).

    Sign convention matches the xgboost model: positive SHAP pushes probability-of-default
    UP (hurts the ACS score), negative SHAP pushes PD DOWN (helps the score).
    """
    helping = sorted([c for c in contributions if c.shap < 0], key=lambda c: c.shap)[:5]
    hurting = sorted([c for c in contributions if c.shap > 0], key=lambda c: c.shap, reverse=True)[:5]
    return helping, hurting


def _parse_blob(blob: Any) -> tuple[list[ShapContribution], float | None]:
    """Parse a shap_values blob into contributions + base_value, auto-detecting format."""
    base_value: float | None = None
    if isinstance(blob, list):
        contributions = parse_xgboost_drivers(blob)
    elif isinstance(blob, dict):
        if "top_drivers" in blob and isinstance(blob["top_drivers"], list):
            contributions = parse_xgboost_drivers(blob["top_drivers"])
        else:
            contributions = parse_shape_a(blob)
        base_value = blob.get("base_value")
    else:
        raise ShapParseError(f"unrecognised shap_values format, got {type(blob).__name__}")
    return contributions, base_value


async def get_score_explanation_from_db(
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    scores_table: str,
) -> ScoreExplanationResult:
    auth.assert_can_access(user_id)
    _validate_table_name(scores_table)
    row = (
        await db.execute(
            text(
                f"""
                SELECT acs_score, shap_values, model_version, created_at
                FROM {scores_table}
                WHERE user_id = :uid
                ORDER BY created_at DESC
                LIMIT 1
                """
            ),
            {"uid": user_id},
        )
    ).first()
    if row is None:
        raise ShapParseError(f"no score row found for user_id={user_id!r}")

    if row.shap_values is None or (isinstance(row.shap_values, dict) and len(row.shap_values) == 0) or (isinstance(row.shap_values, list) and len(row.shap_values) == 0):
        raise ShapParseError(f"no SHAP values computed yet for user_id={user_id!r}")

    contributions, base_value = _parse_blob(row.shap_values)
    helping, hurting = split_contributions(contributions)
    return ScoreExplanationResult(
        tool="get_score_explanation",
        user_id=user_id,
        acs_score=float(row.acs_score),
        as_of=_to_utc(row.created_at) if isinstance(row.created_at, datetime) else datetime.fromtimestamp(0, tz=timezone.utc),
        model_version=row.model_version or "",
        top_helping=helping,
        top_hurting=hurting,
        base_value=base_value,
    )


async def get_score_explanation_from_mock(
    user_id: str,
    auth: AuthContext,
    mock_fixtures: dict[str, dict[str, Any]],
) -> ScoreExplanationResult:
    """Test-only path: read canned fixtures (no DB)."""
    auth.assert_can_access(user_id)
    if user_id not in mock_fixtures:
        raise ShapParseError(f"no mock fixture for user_id={user_id!r}")
    fx = mock_fixtures[user_id]
    contributions, base_value = _parse_blob(fx["shap_values"])
    helping, hurting = split_contributions(contributions)
    return ScoreExplanationResult(
        tool="get_score_explanation",
        user_id=user_id,
        acs_score=float(fx["acs_score"]),
        as_of=fx["as_of"],
        model_version=fx.get("model_version", ""),
        top_helping=helping,
        top_hurting=hurting,
        base_value=base_value,
    )