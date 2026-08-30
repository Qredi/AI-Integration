"""
acs_inference_service.py

Production ACS scoring service for Qredi. Pulls a UMKM's QRIS transaction
and loan-outcome history via the existing repositories, computes the
engineered feature vector, scores it with the trained XGBoost model, and
returns a SHAP-explained payload split into business and technical tiers.

Feature contract
-----------------
model.ubj was trained on 18 columns: the 13 real engineered features plus
5 QRIS-native columns that were constant zero at training time (no HomeCredit
analog existed for them). Because they were zero-variance during training,
XGBoost never learned any split on them — feeding real values into those
5 columns today will NOT improve scoring accuracy, even though the schema
can now compute genuine values for them (qris_transactions already has
customer_hash, merchant_category, is_refund, fraud_flag). Those 5 stay
computed-but-inert until a retrain happens on data where they actually vary
(see RETRAINING NOTES at the bottom). This file computes them for logging /
future-readiness, but scoring always passes the model the same 18-column
shape it was trained on.

Calibration
-----------
The trained model's raw predict_proba() output is systematically miscalibrated
(scale_pos_weight tuning during training inflates raw PD above the true default
rate). This is corrected with sigmoid (Platt) calibration fit on a held-out
validation slice. Sigmoid calibration reduces to two scalars, so inference does
NOT load a CalibratedClassifierCV wrapper — it applies the same closed-form
transform directly — see load_calibrator_config() / apply_sigmoid_calibration()
below). These two values are specific to MODEL_VERSION and MUST be updated
together whenever the model is retrained.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

# Adjust these imports to match your actual repository module paths.
from app.repositories.qris_transaction_repository import QrisTransactionRepository
from app.repositories.loan_outcome_repository import LoanOutcomeRepository

logger = logging.getLogger(__name__)

MODEL_PATH = "./model/model.ubj"
MODEL_VERSION = "v1_homecredit_bootstrap"

ENGINEERED_FEATURES = [
    "total_income_proxy",
    "avg_monthly_income_proxy",
    "avg_ticket_size",
    "income_volatility",
    "balance_volatility",
    "avg_utilization",
    "max_utilization",
    "receivable_trend",
    "dpd_incidence_rate",
    "max_dpd",
    "active_months_ratio",
    "months_since_last_activity",
    "tenure_months",
]

# Zero-variance at training time — computed here for future-readiness only.
QRIS_NATIVE_FEATURES = [
    "unique_customer_ratio",
    "repeat_customer_rate",
    "merchant_category_consistency",
    "refund_rate",
    "fraud_flag_rate",
]

ALL_FEATURES = ENGINEERED_FEATURES + QRIS_NATIVE_FEATURES  # must match training column order exactly

FEATURE_CATEGORIES = {
    "total_income_proxy": "Revenue",
    "avg_monthly_income_proxy": "Revenue",
    "avg_ticket_size": "Revenue",
    "income_volatility": "Cash flow consistency",
    "balance_volatility": "Cash flow consistency",
    "avg_utilization": "Credit usage",
    "max_utilization": "Credit usage",
    "receivable_trend": "Repayment behavior",
    "dpd_incidence_rate": "Repayment behavior",
    "max_dpd": "Repayment behavior",
    "active_months_ratio": "Operating consistency",
    "months_since_last_activity": "Operating consistency",
    "tenure_months": "Operating consistency",
    "unique_customer_ratio": "Customer base",
    "repeat_customer_rate": "Customer base",
    "merchant_category_consistency": "Customer base",
    "refund_rate": "Customer base",
    "fraud_flag_rate": "Customer base",
}

BUSINESS_SUMMARY = {
    ("Credit usage", "positive"): "Uses available credit consistently without exceeding limits",
    ("Credit usage", "negative"): "Credit usage is high relative to typical revenue",
    ("Cash flow consistency", "positive"): "Revenue is steady month to month",
    ("Cash flow consistency", "negative"): "Revenue varies more month to month than typical",
    ("Repayment behavior", "positive"): "Consistent, on-time repayment history",
    ("Repayment behavior", "negative"): "Some history of late or overdue payments",
    ("Revenue", "positive"): "Healthy transaction volume relative to peers",
    ("Revenue", "negative"): "Lower transaction volume than typical",
    ("Operating consistency", "positive"): "Consistently active over the observed period",
    ("Operating consistency", "negative"): "Activity has been sporadic or recently quiet",
    ("Customer base", "positive"): "Stable, repeat customer base",
    ("Customer base", "negative"): "Limited customer repeat/loyalty signal",
}

MIN_TRANSACTIONS_TO_SCORE = 1  # per the 95%-of-QRIS-accounts-are-used assumption; tune once real data exists


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

@dataclass
class FeatureResult:
    features: dict
    is_cold_start: bool  # True if no loan_outcomes exist yet (Tier 1 applicant)
    transaction_count: int


def _slope(y_vals: np.ndarray, x_vals: np.ndarray) -> float:
    if len(x_vals) < 2 or np.all(x_vals == x_vals[0]):
        return 0.0
    return float(np.polyfit(x_vals, y_vals, 1)[0])


def compute_engineered_features(transactions: list) -> dict:
    """The 13 real features, computed directly from qris_transactions rows."""
    if not transactions:
        raise ValueError("No transactions supplied — caller must gate on MIN_TRANSACTIONS_TO_SCORE first")

    df = pd.DataFrame(
        [
            {
                "amount": t.amount,
                "transaction_type": t.transaction_type.value if hasattr(t.transaction_type, "value") else t.transaction_type,
                "transaction_time": t.transaction_time,
            }
            for t in transactions
        ]
    )
    df["month"] = df["transaction_time"].dt.to_period("M")

    payments = df[df["transaction_type"] == "payment"]
    refunds = df[df["transaction_type"] == "refund"]

    monthly_income = payments.groupby("month")["amount"].sum()
    monthly_refunds = refunds.groupby("month")["amount"].sum()
    # Net position proxy — no literal running balance exists in this schema,
    # so approximate it as payments minus refunds per month.
    monthly_net = monthly_income.subtract(monthly_refunds, fill_value=0)

    total_income_proxy = float(monthly_income.sum())
    avg_monthly_income_proxy = float(monthly_income.mean()) if len(monthly_income) else 0.0
    active_months = monthly_income[monthly_income > 0]
    avg_ticket_size = total_income_proxy / len(active_months) if len(active_months) else 0.0

    income_mean = monthly_income.mean() if len(monthly_income) else 0.0
    income_std = monthly_income.std() if len(monthly_income) > 1 else 0.0
    income_volatility = float(income_std / income_mean) if income_mean else 0.0

    net_mean = monthly_net.mean() if len(monthly_net) else 0.0
    net_std = monthly_net.std() if len(monthly_net) > 1 else 0.0
    balance_volatility = float(net_std / net_mean) if net_mean else 0.0

    tenure_months = int(df["month"].nunique())
    active_months_ratio = len(active_months) / tenure_months if tenure_months else 0.0

    last_active_time = payments["transaction_time"].max() if len(payments) else df["transaction_time"].max()
    months_since_last_activity = int(
        (pd.Timestamp.now(tz=last_active_time.tzinfo) - last_active_time).days // 30
    )

    return {
        "total_income_proxy": total_income_proxy,
        "avg_monthly_income_proxy": avg_monthly_income_proxy,
        "avg_ticket_size": avg_ticket_size,
        "income_volatility": income_volatility if not np.isnan(income_volatility) else 0.0,
        "balance_volatility": balance_volatility if not np.isnan(balance_volatility) else 0.0,
        "active_months_ratio": active_months_ratio,
        "months_since_last_activity": months_since_last_activity,
        "tenure_months": tenure_months,
    }


def compute_loan_dependent_features(loan_outcomes: list, avg_monthly_income_proxy: float) -> dict:
    """
    avg_utilization, max_utilization, receivable_trend, dpd_incidence_rate,
    max_dpd — structurally require at least one loan_outcomes row to exist.
    Returns zeros with is_cold_start=True signalling the caller NOT to treat
    these as "good" values — see the cold-start note in score_user().
    """
    if not loan_outcomes:
        return {
            "avg_utilization": 0.0,
            "max_utilization": 0.0,
            "receivable_trend": 0.0,
            "dpd_incidence_rate": 0.0,
            "max_dpd": 0.0,
        }

    utilizations = [
        lo.loan_amount / avg_monthly_income_proxy
        for lo in loan_outcomes
        if avg_monthly_income_proxy > 0
    ]
    dpd_values = [lo.days_past_due or 0 for lo in loan_outcomes]

    due_dates = np.array([lo.due_date.timestamp() for lo in loan_outcomes])
    loan_amounts = np.array([lo.loan_amount for lo in loan_outcomes])

    return {
        "avg_utilization": float(np.mean(utilizations)) if utilizations else 0.0,
        "max_utilization": float(np.max(utilizations)) if utilizations else 0.0,
        "receivable_trend": _slope(loan_amounts, due_dates),
        "dpd_incidence_rate": float(np.mean([d > 0 for d in dpd_values])) if dpd_values else 0.0,
        "max_dpd": float(np.max(dpd_values)) if dpd_values else 0.0,
    }


def compute_qris_native_features(transactions: list) -> dict:
    """
    The 5 columns with a real HomeCredit-free formula, computable directly
    from qris_transactions' own fields. Zero-variance at training time —
    see module docstring. Computed here so the pipeline is retrain-ready
    and so these can be logged/monitored even while inert.
    """
    if not transactions:
        return {f: 0.0 for f in QRIS_NATIVE_FEATURES}

    n = len(transactions)
    customer_hashes = [t.customer_hash for t in transactions if t.customer_hash]
    unique_customers = len(set(customer_hashes))
    repeat_customers = sum(1 for h in set(customer_hashes) if customer_hashes.count(h) > 1)

    categories = [t.merchant_category for t in transactions if t.merchant_category]
    top_category_share = 0.0
    if categories:
        top_category_count = max(categories.count(c) for c in set(categories))
        top_category_share = top_category_count / len(categories)

    refund_rate = sum(1 for t in transactions if t.is_refund) / n
    fraud_flag_rate = sum(1 for t in transactions if t.fraud_flag) / n

    return {
        "unique_customer_ratio": unique_customers / n if n else 0.0,
        "repeat_customer_rate": repeat_customers / unique_customers if unique_customers else 0.0,
        "merchant_category_consistency": top_category_share,
        "refund_rate": refund_rate,
        "fraud_flag_rate": fraud_flag_rate,
    }


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
# Sigmoid (Platt) calibration was chosen over isotonic during training —
# fit on final_model's raw predict_proba() output via
# CalibratedClassifierCV(final_model, method="sigmoid", cv="prefit").
# sklearn's _SigmoidCalibration reduces to two scalars, so inference doesn't
# need to load the CalibratedClassifierCV wrapper at all — just apply the
# same closed-form transform sklearn uses internally:
#
#     calibrated_pd = expit(-(a * raw_pd + b)) = 1 / (1 + exp(a * raw_pd + b))
#
# a/b come from calibrated_model.calibrated_classifiers_[0].calibrators[0],
# logged as MLflow params "calibratior_a" / "calibratior_b" in the training
# notebook's final_model run.
#
# IMPORTANT — MLflow is a training/experiment-tracking tool, not a runtime
# dependency. The live inference service must NEVER call the MLflow tracking
# server on the request path (adds latency + a failure mode unrelated to
# scoring). Instead, treat "reading from MLflow" as a one-time, deploy-time
# export step: after training, pull model.ubj + calibrator_a/b + model_version
# from the winning MLflow run and write them into a small static config
# bundle (JSON file, env vars, or whatever your deploy pipeline already uses)
# that ships alongside the model artifact. The service below only ever reads
# that static bundle.
CALIBRATOR_CONFIG_PATH = "./model/calibrator.json"

# Fallback only — used if calibrator.json is missing so the service fails
# loudly (logged warning + visibly wrong scores) rather than crashing outright.
# Should never actually be hit in a correctly deployed environment.
_FALLBACK_CALIBRATOR_A = -5.269849123241573
_FALLBACK_CALIBRATOR_B = 3.5100113601938956

def acs_transform_percentile(
    pd_hat: float,
    reference_percentiles: list[float],
) -> float:
    reference = np.asarray(
        reference_percentiles,
        dtype=np.float64,
    ).reshape(-1)

    if reference.size == 0:
        raise ValueError(
            "reference_percentiles is empty"
        )

    percentile = np.interp(
        pd_hat,
        reference,
        np.arange(reference.size),
    )

    return round(
        100.0 - percentile,
        1,
    )

def load_calibrator_config(config_path: str = CALIBRATOR_CONFIG_PATH) -> dict:
    """
    Reads calibrator.json, produced once at release time by
    export_calibrator_params() in finalized.py (the deploy-pipeline script
    that lives alongside the training experiments, not in this service).
    This is the ONLY source of calibration values in production — this
    module never imports mlflow itself.
    """
    if not os.path.exists(config_path):
        logger.warning(
            "calibrator config not found at %s — falling back to hardcoded "
            "placeholders. Scores will be miscalibrated until finalized.py "
            "is run for the model_version actually being served.",
            config_path,
        )
        return {
            "calibrator_a": _FALLBACK_CALIBRATOR_A,
            "calibrator_b": _FALLBACK_CALIBRATOR_B,
            "model_version": MODEL_VERSION,
        }

    with open(config_path) as f:
        config = json.load(f)

    if config.get("model_version") != MODEL_VERSION:
        logger.warning(
            "calibrator.json model_version=%s does not match this service's "
            "MODEL_VERSION=%s — model.ubj and calibrator.json may be out of sync.",
            config.get("model_version"), MODEL_VERSION,
        )

    return config


def apply_sigmoid_calibration(raw_pd: float, a: float, b: float) -> float:
    return float(1.0 / (1.0 + np.exp(a * raw_pd + b)))


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class ACSModel:
    def __init__(
        self,
        model_path: str = MODEL_PATH,
        background_data: Optional[pd.DataFrame] = None,
        calibrator_a: Optional[float] = None,
        calibrator_b: Optional[float] = None,
        calibrator_config_path: str = CALIBRATOR_CONFIG_PATH,
    ):
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)
        self.explainer = shap.TreeExplainer(self.model, background_data)

        if calibrator_a is not None and calibrator_b is not None:
            self.calibrator_a = calibrator_a
            self.calibrator_b = calibrator_b
        else:
            config = load_calibrator_config(calibrator_config_path)
            self.calibrator_a = config["calibrator_a"]
            self.calibrator_b = config["calibrator_b"]
            self.reference_percentiles = config["reference_percentiles"]

    def predict_raw_pd(self, feature_row: pd.DataFrame) -> float:
        """Uncalibrated model output — kept available for monitoring/drift checks only."""
        return float(self.model.predict_proba(feature_row)[:, 1][0])

    def predict_pd(self, feature_row: pd.DataFrame) -> float:
        """Calibrated PD — this is what ACS scoring must use."""
        raw_pd = self.predict_raw_pd(feature_row)
        return apply_sigmoid_calibration(raw_pd, self.calibrator_a, self.calibrator_b)

    def explain(self, feature_row: pd.DataFrame):
        # SHAP explains final_model's raw structure — calibration is a
        # separate downstream transform and does not need its own explainer.
        return self.explainer(feature_row)


def acs_transform(probability_of_default: float, reference_percentiles: list) -> float:
    """Higher score = safer. Linear inversion for PoC — see notebook note on
    upgrading to log-odds scaling once calibration is validated on real data."""
    return round((1 - probability_of_default) * 100, 1)


def risk_level_from_score(acs_score: float) -> str:
    if acs_score >= 70:
        return "low"
    if acs_score >= 40:
        return "medium"
    return "high"


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class ACSInferenceService:
    def __init__(
        self,
        db_session,
        model: Optional[ACSModel] = None,
        transaction_window_months: int = 6,
    ):
        self.qris_repo = QrisTransactionRepository(db_session)
        self.loan_repo = LoanOutcomeRepository(db_session)
        self.model = model or ACSModel()
        # TODO: If next phase, implement this
        self.transaction_window_months = transaction_window_months

    def build_feature_vector(self, user_id: UUID) -> FeatureResult:
        transactions = self.qris_repo.get_by_user(user_id, limit=10_000)
        if len(transactions) < MIN_TRANSACTIONS_TO_SCORE:
            raise ValueError(
                f"user_id={user_id} has {len(transactions)} transactions — "
                f"insufficient history to score, do not write a scores row"
            )

        loan_outcomes = self.loan_repo.get_by_borrower(user_id, limit=1_000)

        engineered = compute_engineered_features(transactions)
        loan_dependent = compute_loan_dependent_features(
            loan_outcomes, engineered["avg_monthly_income_proxy"]
        )
        qris_native = compute_qris_native_features(transactions)

        features = {**engineered, **loan_dependent, **qris_native}
        is_cold_start = len(loan_outcomes) == 0

        return FeatureResult(features=features, is_cold_start=is_cold_start, transaction_count=len(transactions))

    def score_user(self, user_id: UUID, technical_scope: bool = False) -> dict:
        result = self.build_feature_vector(user_id)

        if result.is_cold_start:
            logger.info(
                "user_id=%s is cold-start (no loan_outcomes) — "
                "avg_utilization/max_utilization/receivable_trend/dpd_incidence_rate/max_dpd "
                "are 0.0 by construction, not learned zero-risk signal. "
                "Treat this score as Tier 1 (weaker evidence) for lending-limit policy.",
                user_id,
            )

        feature_row = pd.DataFrame([{col: result.features[col] for col in ALL_FEATURES}])

        raw_pd = self.model.predict_raw_pd(feature_row)
        print(f"raw (uncalibrated) PD: {raw_pd}")
        pd_hat = apply_sigmoid_calibration(raw_pd, self.model.calibrator_a, self.model.calibrator_b)
        print(self.model.reference_percentiles)
        acs_score = acs_transform_percentile(pd_hat, self.model.reference_percentiles)
        print(f"raw_pd: {raw_pd}")
        print(f"pd_hat: {pd_hat}")
        print(f"reference_min: {self.model.reference_percentiles[0]}")
        print(f"reference_max: {self.model.reference_percentiles[-1]}")
        risk_level = risk_level_from_score(acs_score)

        shap_values = self.model.explain(feature_row)
        contributions = sorted(
            zip(ALL_FEATURES, shap_values.values[0], feature_row.iloc[0].values),
            key=lambda t: abs(t[1]),
            reverse=True,
        )

        category_totals: dict = {}
        for name, shap_val, _raw in contributions:
            cat = FEATURE_CATEGORIES[name]
            category_totals[cat] = category_totals.get(cat, 0.0) + float(shap_val)
        top_categories = sorted(category_totals.items(), key=lambda t: abs(t[1]), reverse=True)[:3]

        business_explanation = [
            {
                "category": cat,
                "impact": "negative" if total > 0 else "positive",
                "summary": BUSINESS_SUMMARY[(cat, "negative" if total > 0 else "positive")],
            }
            for cat, total in top_categories
        ]

        payload = {
            "user_id": str(user_id),
            "acs_score": acs_score,
            "risk_level": risk_level,
            "model_version": MODEL_VERSION,
            "is_cold_start": result.is_cold_start,
            "transaction_count": result.transaction_count,
            "scored_at": datetime.now(timezone.utc).isoformat(),
            "business_explanation": business_explanation,
        }

        if technical_scope:
            payload["technical_explanation"] = {
                "probability_of_default": round(pd_hat, 4),
                "probability_of_default_raw_uncalibrated": round(raw_pd, 4),
                "top_drivers": [
                    {
                        "feature": name,
                        "shap_contribution": round(float(val), 4),
                        "direction": "negative" if val > 0 else "positive",
                        "raw_value": round(float(raw), 4),
                    }
                    for name, val, raw in contributions[:5]
                ],
            }

        return payload


# ---------------------------------------------------------------------------
# RETRAINING NOTES (not wired up — for the next phase, not this PoC)
# ---------------------------------------------------------------------------
# Once a synthetic or real dataset with enough qris_transactions volume and
# varied customer_hash / merchant_category / is_refund / fraud_flag values
# exists, QRIS_NATIVE_FEATURES stop being zero-variance. At that point:
#
#   1. Rebuild the training matrix with compute_qris_native_features() run
#      over real per-user transaction history instead of hardcoded zeros.
#   2. Retrain XGBoost + rerun the Optuna search — do not just fine-tune the
#      old model, since these 5 features were unused during the original
#      split-finding process and the tree structure never considered them.
#   3. Recalibrate (sigmoid) on a fresh held-out slice — do not reuse v1's
#      CALIBRATOR_CONFIG_PATH's calibrator.json, they were fit against v1's raw probability
#      distribution and will misrepresent v2's PD outputs.
#   4. Bump MODEL_VERSION (e.g. "v2_qris_native") and backfill scores.model_version
#      so historical comparisons in loan_outcomes stay traceable to the model
#      generation that produced them (see the score_id FK argument from earlier).
#   5. A/B or shadow-score v2 against v1 on the same live traffic before cutover
#      — the ablation study (13 vs 8 features) showed real accuracy is sensitive
#      to feature availability, so don't assume v2 > v1 without measuring it.