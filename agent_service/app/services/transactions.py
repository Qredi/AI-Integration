"""Async DB engine + read-only session factory for the agent service.

Security posture (important — read carefully):
  * The dedicated DB role ``agent_readonly`` is granted SELECT ON
    ``qris_transactions`` and ``scores`` ONLY. It has NO access to ``users``
    (password hashes), ``repayments`` (lender PII), ``matches``, or
    ``audit_log``.
  * Every connection issues ``SET default_transaction_read_only = ON``
    and ``SET statement_timeout = <s>`` on checkout, so even a wrongly-
    constructed query cannot mutate or run long.
  * The whole generator wiring is async; tools borrow a session per call.

Provisioning SQL lives in ``scripts/provision_readonly_role.sql`` next to
this service; bring it up with psql against the target database before
running the agent service.
"""
from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger("db")

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def _build_engine(settings: Settings) -> AsyncEngine:
    return create_async_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=2,
        pool_recycle=1800,
        connect_args={
            # Per-connection bootstrap: read-only + statement timeout, applied
            # at the protocol layer so they cannot be forgotten.
            "server_settings": {
                "default_transaction_read_only": "on",
                "statement_timeout": str(settings.statement_timeout_s * 1000),
            },
        },
    )


def get_engine(settings: Settings) -> AsyncEngine:
    global _engine
    if _engine is None:
        log.info("creating async engine against %s", settings.database_url.split("@")[-1])
        _engine = _build_engine(settings)
    return _engine


def get_sessionmaker(settings: Settings) -> async_sessionmaker[AsyncSession]:
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(
            get_engine(settings),
            expire_on_commit=False,
            class_=AsyncSession,
        )
    return _sessionmaker


async def dispose_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _sessionmaker = None


async def verify_db_timezone(settings: Settings) -> None:
    sessionmaker = get_sessionmaker(settings)
    try:
        async with sessionmaker() as db:
            row = (await db.execute(text("SHOW timezone"))).scalar_one()
    except Exception:
        log.warning("could not verify DB timezone (DB unreachable?), assuming UTC")
        return
    tz = str(row).upper()
    if tz != "UTC":
        msg = f"Postgres server timezone is '{tz}', expected 'UTC'. The agent assumes all naive DB datetimes are UTC; timezone mismatch will shift all time-based analytics."
        if settings.env != "dev":
            raise RuntimeError(msg)
        log.warning(msg)
    else:
        log.info("DB timezone verified: UTC")