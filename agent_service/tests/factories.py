"""Test fixtures: deterministic mock SHAP blobs + users.

These factories let M0/M2 run end-to-end with no live Postgres and no
xgboost_service. They are also the golden seeds for the agent's golden
prompt suite.
"""
from __future__ import annotations

from datetime import datetime, timezone

# ── A mock shap_values blob in shape A (parallel arrays) ──────
# Sign convention: positive shap pushes PD up (hurts acs_score).
SHAP_BLOB_A = {
    "features": [
        "total_income_proxy",
        "avg_ticket_size",
        "fraud_flag_rate",
        "tenure_months",
        "refund_rate",
        "unique_customer_ratio",
    ],
    "values": [5500000.0, 125000.0, 0.05, 24, 0.02, 0.35],
    "shap": [-2.40, -1.85, +2.10, -0.35, +0.15, -0.20],
    "score_direction": "higher_is_better",
    "base_value": 50.0,
}

# A second user with an inverted profile (low score, fraud-heavy).
SHAP_BLOB_B = {
    "features": [
        "total_income_proxy",
        "avg_ticket_size",
        "fraud_flag_rate",
        "tenure_months",
        "refund_rate",
        "unique_customer_ratio",
    ],
    "values": [1200000.0, 38000.0, 0.22, 6, 0.08, 0.12],
    "shap": [+1.10, +0.60, +3.20, +0.45, -0.05, +0.80],
    "score_direction": "higher_is_better",
    "base_value": 50.0,
}

# A malformed blob: parallel arrays of mismatched length. The adapter
# MUST raise ShapParseError on this.
SHAP_BLOB_BAD_LEN = {
    "features": ["a", "b", "c"],
    "values": [1.0, 2.0],
    "shap": [0.1, 0.2, 0.3],
    "score_direction": "higher_is_better",
}

# A blob whose score_direction is wrong (lower_isbetter) — must be rejected.
SHAP_BLOB_BAD_DIR = {
    "features": ["a"],
    "values": [1.0],
    "shap": [0.1],
    "score_direction": "lower_is_better",
}

# A blob in the xgboost list-of-objects format (top_drivers from technical_explanation).
SHAP_BLOB_XGBOOST_LIST = [
    {"feature": "total_income_proxy", "shap_contribution": -2.40, "direction": "positive", "raw_value": 5500000.0},
    {"feature": "avg_ticket_size", "shap_contribution": -1.85, "direction": "positive", "raw_value": 125000.0},
    {"feature": "fraud_flag_rate", "shap_contribution": +2.10, "direction": "negative", "raw_value": 0.05},
    {"feature": "tenure_months", "shap_contribution": -0.35, "direction": "positive", "raw_value": 24.0},
    {"feature": "refund_rate", "shap_contribution": +0.15, "direction": "negative", "raw_value": 0.02},
    {"feature": "unique_customer_ratio", "shap_contribution": -0.20, "direction": "positive", "raw_value": 0.35},
]


def mock_score_fixtures() -> dict[str, dict]:
    """Return the {user_id: score_row} map the mock score provider reads."""
    return {
        "user-A": {
            "acs_score": 78.0,
            "shap_values": SHAP_BLOB_A,
            "model_version": "0.1.0-mock",
            "as_of": datetime(2026, 7, 12, 3, 0, 0, tzinfo=timezone.utc),
        },
        "user-B": {
            "acs_score": 41.0,
            "shap_values": SHAP_BLOB_B,
            "model_version": "0.1.0-mock",
            "as_of": datetime(2026, 7, 12, 3, 0, 0, tzinfo=timezone.utc),
        },
        "user-C": {
            "acs_score": 78.0,
            "shap_values": SHAP_BLOB_XGBOOST_LIST,
            "model_version": "v1_homecredit_bootstrap",
            "as_of": datetime(2026, 7, 12, 3, 0, 0, tzinfo=timezone.utc),
        },
    }