"""Fixed analytics functions over the ``qris_transactions`` table.

Why fixed functions and NOT LLM-generated SQL:
  * correctness is paramount in a credit-scoring product. Hand-written,
    unit-tested aggregations cannot subtly mis-GROUP or trip NULL edge cases.
  * every function assumes a parametrized ``user_id`` and the auth seam
    asserts ``auth.user_id == user_id`` before any query runs — preventing
    cross-user data leakage even if a future caller passes the wrong id.
  * read-only + statement_timeout are enforced at the connection level
    (see services/transactions.py), so the role literally cannot mutate.

Business logic is split from tool wrapping on purpose: the async funcs
below are plain, unit-testable Python. ``as_langchain_tools`` produces
the @tool descriptors that the LLM sees; only the user-facing params
(``since``, ``granularity``, ``window``, ``top_n``) are exposed to the LLM.
``user_id`` / ``auth`` / ``db`` are bound at construction, never model-controlled.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.models.schemas import (
    AverageAmountResult,
    BusiestDayResult,
    FraudRateResult,
    MerchantBreakdownResult,
    TransactionSummaryResult,
    VolumeTrendResult,
)
from app.services.scoping import AuthContext

log = get_logger("tools.transactions")

_DOW_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
_DOW_PG = ["Minggu", "Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"]

_TABLE_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_TS_COL = "COALESCE(transaction_time, created_at)"


def _validate_table_name(name: str) -> None:
    if not _TABLE_NAME_RE.match(name):
        raise ValueError(f"invalid table name: {name!r}")


def _ensure_scope(auth: AuthContext, user_id: str) -> None:
    """Defense-in-depth: every tool re-runs the scope assertion."""
    auth.assert_can_access(user_id)


def _parse_since(since: datetime | None) -> datetime:
    return since if since is not None else datetime(1970, 1, 1, tzinfo=timezone.utc)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


async def get_busiest_day_of_week(
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    since: datetime | None = None,
    *,
    table_name: str = "qris_transactions",
    transaction_type: str = "PAYMENT",
) -> BusiestDayResult:
    """Return the day-of-week with the most transactions for this user."""
    _ensure_scope(auth, user_id)
    _validate_table_name(table_name)
    cutoff = _parse_since(since)
    rows = (
        await db.execute(
            text(
                f"""
                SELECT EXTRACT(DOW FROM {_TS_COL})::int AS dow, COUNT(*) AS cnt
                FROM {table_name}
                WHERE user_id = :uid AND {_TS_COL} >= :since AND transaction_type = :txn_type
                GROUP BY dow
                ORDER BY cnt DESC
                LIMIT 1
                """
            ),
            {"uid": user_id, "since": cutoff, "txn_type": transaction_type},
        )
    ).first()
    total = (
        await db.execute(
            text(
                f"SELECT COUNT(*) FROM {table_name} WHERE user_id = :uid AND {_TS_COL} >= :since AND transaction_type = :txn_type"
            ),
            {"uid": user_id, "since": cutoff, "txn_type": transaction_type},
        )
    ).scalar_one()
    if not rows or total == 0:
        return BusiestDayResult(
            tool="get_busiest_day_of_week",
            user_id=user_id,
            day_of_week="-",
            transaction_count=0,
            share_of_total=0.0,
        )
    dow = int(rows.dow)
    return BusiestDayResult(
        tool="get_busiest_day_of_week",
        user_id=user_id,
        day_of_week=_DOW_PG[dow],
        transaction_count=int(rows.cnt),
        share_of_total=int(rows.cnt) / total,
    )


async def get_average_transaction_amount(
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    since: datetime | None = None,
    *,
    table_name: str = "qris_transactions",
    transaction_type: str = "PAYMENT",
) -> AverageAmountResult:
    """Mean / median / p90 / count of `amount` for this user (IDR)."""
    _ensure_scope(auth, user_id)
    _validate_table_name(table_name)
    cutoff = _parse_since(since)
    row = (
        await db.execute(
            text(
                f"""
                SELECT
                    COALESCE(AVG(amount), 0)               AS mean,
                    COALESCE(percentile_cont(0.5)  WITHIN GROUP (ORDER BY amount), 0) AS median,
                    COALESCE(percentile_cont(0.9) WITHIN GROUP (ORDER BY amount), 0) AS p90,
                    COUNT(*)                                AS cnt
                FROM {table_name}
                WHERE user_id = :uid AND {_TS_COL} >= :since AND transaction_type = :txn_type
                """
            ),
            {"uid": user_id, "since": cutoff, "txn_type": transaction_type},
        )
    ).one()
    return AverageAmountResult(
        tool="get_average_transaction_amount",
        user_id=user_id,
        mean=float(row.mean),
        median=float(row.median),
        p90=float(row.p90),
        count=int(row.cnt),
    )


async def get_transaction_volume_trend(
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    granularity: Literal["day", "week"] = "day",
    window: Literal["30d", "90d"] = "30d",
    *,
    table_name: str = "qris_transactions",
    transaction_type: str = "PAYMENT",
) -> VolumeTrendResult:
    """Transaction count per day (or week) over the trailing window."""
    _ensure_scope(auth, user_id)
    _validate_table_name(table_name)
    if granularity not in ("day", "week"):
        raise ValueError(f"invalid granularity: {granularity!r}")
    if window not in ("30d", "90d"):
        raise ValueError(f"invalid window: {window!r}")
    days = 30 if window == "30d" else 90
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    trunc = "day" if granularity == "day" else "week"
    rows = (
        await db.execute(
            text(
                f"""
                SELECT date_trunc('{trunc}', {_TS_COL}) AS bucket, COUNT(*) AS cnt
                FROM {table_name}
                WHERE user_id = :uid AND {_TS_COL} >= :since AND transaction_type = :txn_type
                GROUP BY bucket
                ORDER BY bucket ASC
                """
            ),
            {"uid": user_id, "since": cutoff, "txn_type": transaction_type},
        )
    ).all()

    return VolumeTrendResult(
        tool="get_transaction_volume_trend",
        user_id=user_id,
        granularity=granularity,
        points=[(_to_utc(r.bucket), int(r.cnt)) for r in rows],
    )


async def get_transaction_count_by_merchant(
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    since: datetime | None = None,
    top_n: int = 10,
    *,
    table_name: str = "qris_transactions",
    transaction_type: str = "PAYMENT",
) -> MerchantBreakdownResult:
    """Top-N merchants by transaction count for this user."""
    _ensure_scope(auth, user_id)
    _validate_table_name(table_name)
    cutoff = _parse_since(since)
    rows = (
        await db.execute(
            text(
                f"""
                SELECT merchant_name, COUNT(*) AS cnt
                FROM {table_name}
                WHERE user_id = :uid AND {_TS_COL} >= :since AND merchant_name IS NOT NULL AND transaction_type = :txn_type
                GROUP BY merchant_name
                ORDER BY cnt DESC
                LIMIT :n
                """
            ),
            {"uid": user_id, "since": cutoff, "n": top_n, "txn_type": transaction_type},
        )
    ).all()
    total = (
        await db.execute(
            text(
                f"SELECT COUNT(*) FROM {table_name} WHERE user_id = :uid AND {_TS_COL} >= :since AND transaction_type = :txn_type"
            ),
            {"uid": user_id, "since": cutoff, "txn_type": transaction_type},
        )
    ).scalar_one()
    return MerchantBreakdownResult(
        tool="get_transaction_count_by_merchant",
        user_id=user_id,
        top_merchants=[(r.merchant_name, int(r.cnt)) for r in rows],
        total_count=int(total),
    )


async def get_fraud_flag_rate(
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    *,
    table_name: str = "qris_transactions",
    transaction_type: str = "PAYMENT",
) -> FraudRateResult:
    """Share of transactions flagged (fraud_flag=true) over 30d and 90d."""
    _ensure_scope(auth, user_id)
    _validate_table_name(table_name)
    cutoff_30 = datetime.now(timezone.utc) - timedelta(days=30)
    cutoff_90 = datetime.now(timezone.utc) - timedelta(days=90)

    async def _rate(since: datetime) -> float:
        row = (
            await db.execute(
                text(
                    f"""
                    SELECT
                        COUNT(*) FILTER (WHERE fraud_flag) AS flagged,
                        COUNT(*) AS total
                    FROM {table_name}
                    WHERE user_id = :uid AND {_TS_COL} >= :since AND transaction_type = :txn_type
                    """
                ),
                {"uid": user_id, "since": since, "txn_type": transaction_type},
            )
        ).one()
        return (int(row.flagged) / int(row.total)) if int(row.total) > 0 else 0.0

    return FraudRateResult(
        tool="get_fraud_flag_rate",
        user_id=user_id,
        rate_30d=await _rate(cutoff_30),
        rate_90d=await _rate(cutoff_90),
    )


async def get_transaction_summary(
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    *,
    table_name: str = "qris_transactions",
    transaction_type: str = "PAYMENT",
) -> TransactionSummaryResult:
    """Headline summary: count, volume, mean/median/p90, recency, history age."""
    _ensure_scope(auth, user_id)
    _validate_table_name(table_name)
    row = (
        await db.execute(
            text(
                f"""
                SELECT
                    COUNT(*)                                                    AS total_count,
                    COALESCE(SUM(amount), 0)                                    AS total_volume,
                    COALESCE(AVG(amount), 0)                                    AS mean_amount,
                    COALESCE(percentile_cont(0.5)  WITHIN GROUP (ORDER BY amount), 0) AS median_amount,
                    COALESCE(percentile_cont(0.9) WITHIN GROUP (ORDER BY amount), 0) AS p90_amount,
                    MIN({_TS_COL})                                              AS first_txn_at,
                    MAX({_TS_COL})                                              AS last_txn_at,
                    COUNT(DISTINCT merchant_name)                               AS distinct_merchants
                FROM {table_name}
                WHERE user_id = :uid AND transaction_type = :txn_type
                """
            ),
            {"uid": user_id, "txn_type": transaction_type},
        )
    ).one()
    if int(row.total_count) == 0:
        return TransactionSummaryResult(
            tool="get_transaction_summary",
            user_id=user_id,
            total_count=0,
            total_volume_idr=0.0,
            mean_amount=0.0,
            median_amount=0.0,
            p90_amount=0.0,
            first_txn_at=datetime.now(timezone.utc),
            last_txn_at=datetime.now(timezone.utc),
            distinct_merchants=0,
        )

    return TransactionSummaryResult(
        tool="get_transaction_summary",
        user_id=user_id,
        total_count=int(row.total_count),
        total_volume_idr=float(row.total_volume),
        mean_amount=float(row.mean_amount),
        median_amount=float(row.median_amount),
        p90_amount=float(row.p90_amount),
        first_txn_at=_to_utc(row.first_txn_at),
        last_txn_at=_to_utc(row.last_txn_at),
        distinct_merchants=int(row.distinct_merchants),
    )


async def run_transaction_tool(
    name: str,
    user_id: str,
    auth: AuthContext,
    db: AsyncSession,
    kwargs: dict,
    *,
    table_name: str = "qris_transactions",
    transaction_type: str = "PAYMENT",
):
    """Dispatch helper used by the agent's ToolNode equivalent."""
    funcs = {
        "get_busiest_day_of_week": get_busiest_day_of_week,
        "get_average_transaction_amount": get_average_transaction_amount,
        "get_transaction_volume_trend": get_transaction_volume_trend,
        "get_transaction_count_by_merchant": get_transaction_count_by_merchant,
        "get_fraud_flag_rate": get_fraud_flag_rate,
        "get_transaction_summary": get_transaction_summary,
    }
    if name not in funcs:
        raise ValueError(f"unknown transaction tool: {name!r}")
    return await funcs[name](user_id=user_id, auth=auth, db=db, table_name=table_name, transaction_type=transaction_type, **kwargs)
