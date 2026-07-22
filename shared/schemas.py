"""Cross-service contract: the on-disk shape of ``scores.shap_values`` JSON.

This file lives in ``shared/`` so it is owned JOINTLY:
  - the agent service is the CONSUMER,
  - the xgboost_service is the PRODUCER.

Confirmed shape (option A — parallel arrays) per discussion with the team.
The producer guarantees:
  * ``len(features) == len(values) == len(shap)`` (parallel arrays)
  * sign convention: positive ``shap`` pushes probability-of-default UP
    (hurts the ACS score), negative ``shap`` pushes PD DOWN (helps the
    score). This matches the xgboost model's native SHAP output.
  * ``score_direction``: ``higher_is_better``. ACS score = 0-100, higher
    is safer (lower default risk).
  * entries are unsorted (consumer truncates/sorts)
  * all contributions are included (no pre-truncation)

Notes for the ``scores`` table row (outside this blob — the producer
must also satisfy the backend's row schema):
  * ``risk_level`` (``NOT NULL``): derived by the backend's
    ``ScoreService._derive_risk_level(acs_score)``. If the producer writes
    directly to the DB (bypassing the backend HTTP API), it MUST set
    ``risk_level`` itself — the column is ``NOT NULL`` and the INSERT will
    fail without it.

The agent service parses this envelope into ``list[ShapContribution]``
via an adapter in ``app/services/tools/score_explainer.py``. If the
producer later moves to a list-of-objects shape, only the adapter changes.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ShapEnvelopeShapeA(BaseModel):
    """The JSON blob stored in ``scores.shap_values``.

    Parallel-array form (shape A). Adapter asserts all three arrays have
    equal length so a producer-side column reorder / length mismatch fails
    LOUDLY rather than silently producing wrong advice.
    """

    features: list[str] = Field(..., description="Raw model feature names, in fixed order.")
    values: list[float | None] = Field(..., description="Current feature value for this user.")
    shap: list[float] = Field(..., description="Signed SHAP value; positive pushes probability-of-default up (hurts acs_score).")
    score_direction: Literal["higher_is_better", "lower_is_better"] = Field(
        default="higher_is_better",
        description="Score monotonicity. Must be higher_is_better per contract.",
    )
    base_value: float | None = Field(default=None, description="Explainer baseline E[f(x)] if available.")

    @model_validator(mode="after")
    def _arrays_equal_length(self) -> "ShapEnvelopeShapeA":
        n = len(self.features)
        if not (len(self.values) == n and len(self.shap) == n):
            raise ValueError(
                f"shap envelope arrays must be equal length; got {n}, "
                f"{len(self.values)}, {len(self.shap)}"
            )
        return self

    @model_validator(mode="after")
    def _direction_locked(self) -> "ShapEnvelopeShapeA":
        if self.score_direction != "higher_is_better":
            raise ValueError(
                "score_direction must be 'higher_is_better' per contract (acs_score 0-100, higher better)."
            )
        return self