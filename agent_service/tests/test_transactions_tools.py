"""Integration tests for the transaction-metrics tools.

These hit a live Postgres; skipped unless QREDI_TEST_DB=1 is set and a
read-only role is configured. Seeded by tests/factories via the
``seed_fixtures`` helper (define against your dev DB).
"""
from __future__ import annotations

import os

import pytest
from fastapi import HTTPException

from app.services.scoping import AuthContext

pytestmark = pytest.mark.skipif(
    os.environ.get("QREDI_TEST_DB") != "1",
    reason="set QREDI_TEST_DB=1 to run live DB integration tests",
)

_TEST_USER_A = "00000000-0000-0000-0000-000000000001"
_TEST_USER_B = "00000000-0000-0000-0000-000000000002"


@pytest.mark.asyncio
async def test_busiest_day_scoped_to_user(monkeypatch):
    from app.core.config import Settings, reset_settings_for_tests
    from app.services.transactions import get_sessionmaker, dispose_engine
    from app.services.tools.transactions import get_busiest_day_of_week

    reset_settings_for_tests()
    s = Settings()
    auth = AuthContext(user_id=_TEST_USER_A, role="umkm")
    sm = get_sessionmaker(s)
    try:
        async with sm() as db:
            result = await get_busiest_day_of_week(_TEST_USER_A, auth, db)
        assert result.day_of_week in {"Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu", "-"}
    finally:
        await dispose_engine()


@pytest.mark.asyncio
async def test_cross_user_scope_denies():
    from app.services.tools.transactions import get_busiest_day_of_week

    auth = AuthContext(user_id=_TEST_USER_A, role="umkm")
    from app.core.config import Settings, reset_settings_for_tests
    from app.services.transactions import get_sessionmaker, dispose_engine

    reset_settings_for_tests()
    s = Settings()
    sm = get_sessionmaker(s)
    try:
        async with sm() as db:
            with pytest.raises(HTTPException) as excinfo:
                await get_busiest_day_of_week(_TEST_USER_B, auth, db)
            assert excinfo.value.status_code == 403
    finally:
        await dispose_engine()