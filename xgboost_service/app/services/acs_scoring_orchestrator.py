"""
acs_score_writer.py

Runs ACS inference and persists the result as a Score row. Always
computes technical_scope=True internally so storage is complete
regardless of what the caller asked to see — the SHAP contributions
are computed either way inside score_user(), so there's no cost to
storing them even when the response won't include them.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.orm import Session

from app.models.enums import RiskLevel
from app.repositories.score_repository import ScoreRepository
from app.services.acs_inference_service import ACSInferenceService, MODEL_VERSION

RISK_LEVEL_MAP = {
    "low": RiskLevel.LOW,
    "medium": RiskLevel.MEDIUM,
    "high": RiskLevel.HIGH,
}


def map_score_payload_to_model(payload: dict) -> dict:
    """Pure mapping — inference payload dict -> Score.create() kwargs."""
    tech = payload.get("technical_explanation", {})

    return {
        "acs_score": payload["acs_score"],
        "risk_level": RISK_LEVEL_MAP[payload["risk_level"]],
        "confidence_score": tech.get("probability_of_default"),
        "prediction_label": "cold_start" if payload["is_cold_start"] else "standard",
        "shap_values": tech.get("top_drivers"),
        "top_features": payload["business_explanation"],
        "rag_context": {
            "transaction_count": payload["transaction_count"],
            "is_cold_start": payload["is_cold_start"],
            "scored_at": payload["scored_at"],
        },
        "model_version": payload.get("model_version", MODEL_VERSION),
    }


def score_and_write(db: Session, user_id: UUID, technical_scope: bool = False) -> dict:
    """
    Runs inference (always with technical_scope=True internally, so the
    DB row is always complete), persists a Score row, and returns the
    payload trimmed to what the caller actually asked for — this is what
    the router hands straight to ACSScoreResponse.
    """
    inference_service = ACSInferenceService(db_session=db)
    payload = inference_service.score_user(user_id=user_id, technical_scope=True)

    score_repo = ScoreRepository(db)
    score_repo.create(user_id=user_id, **map_score_payload_to_model(payload))

    if not technical_scope:
        payload = {k: v for k, v in payload.items() if k != "technical_explanation"}

    return payload