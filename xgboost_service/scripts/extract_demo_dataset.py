"""
extract_demo_dataset.py

Pulls every seeded UMKM's QRIS transaction + loan-outcome history from the
database, runs it through the exact same feature-engineering functions used
by the live service (compute_engineered_features, compute_loan_dependent_features,
compute_qris_native_features from acs_inference_service.py), and writes the
resulting feature matrix to a single parquet file.

Reuses those functions rather than reimplementing them, so the numbers here
are guaranteed to match what score_user() would produce for the same users —
this is meant purely as a reference-population export for the percentile
recalibration step, not a second copy of the feature logic.

Output is meant to be read directly in acs_xgboost_trial.ipynb as:
    demo_rows = pd.read_parquet("demo_dataset.parquet")

Run standalone:
    python extract_demo_dataset.py --output demo_dataset.parquet
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

# Adjust these three imports to match your actual project layout.
from app.database import SessionLocal
from app.repositories.qris_transaction_repository import QrisTransactionRepository
from app.repositories.loan_outcome_repository import LoanOutcomeRepository
from app.repositories.user_repository import UserRepository  # adjust name/method if different

from app.services.acs_inference_service import (
    ALL_FEATURES,
    MIN_TRANSACTIONS_TO_SCORE,
    compute_engineered_features,
    compute_loan_dependent_features,
    compute_qris_native_features,
)

logger = logging.getLogger(__name__)


def extract_all_users(db_session) -> pd.DataFrame:
    """
    One row per user who clears MIN_TRANSACTIONS_TO_SCORE — same gate
    build_feature_vector() applies in production, so this dataset only
    contains users the live service would actually be willing to score.
    """
    qris_repo = QrisTransactionRepository(db_session)
    loan_repo = LoanOutcomeRepository(db_session)
    user_repo = UserRepository(db_session)

    rows = []
    skipped = 0

    for user in user_repo.get_all():  # adjust to your actual "list all users" method
        transactions = qris_repo.get_by_user(user.id, limit=10_000)
        if len(transactions) < MIN_TRANSACTIONS_TO_SCORE:
            skipped += 1
            continue

        loan_outcomes = loan_repo.get_by_borrower(user.id, limit=1_000)

        engineered = compute_engineered_features(transactions)
        loan_dependent = compute_loan_dependent_features(
            loan_outcomes, engineered["avg_monthly_income_proxy"]
        )
        qris_native = compute_qris_native_features(transactions)

        row = {**engineered, **loan_dependent, **qris_native}
        row["user_id"] = str(user.id)
        row["is_cold_start"] = len(loan_outcomes) == 0
        row["transaction_count"] = len(transactions)
        rows.append(row)

    logger.info("extracted %d users, skipped %d (insufficient transactions)", len(rows), skipped)

    df = pd.DataFrame(rows)
    ordered_cols = ["user_id", "is_cold_start", "transaction_count"] + ALL_FEATURES
    return df[ordered_cols]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="demo_dataset.parquet", help="Output parquet path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    db_session = SessionLocal()
    try:
        df = extract_all_users(db_session)
    finally:
        db_session.close()

    df.to_parquet(args.output, index=False)
    logger.info("wrote %d rows x %d columns to %s", len(df), len(df.columns), args.output)
    print(df[ALL_FEATURES].describe())


if __name__ == "__main__":
    main()