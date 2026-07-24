"""Application settings for the agent service.

Loaded from environment via pydantic-settings. One Settings instance is
created at app startup and injected into the agent + tools.
"""
from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ── Runtime ─────────────────────────────────────────────────
    env: Literal["dev", "staging", "prod"] = "dev"

    # ── Database (read-only role DSN in prod) ───────────────────
    database_url: str = "postgresql+asyncpg://agent_readonly:agent_ro@localhost:5432/qredi"
    transactions_table: str = "qris_transactions"
    scores_table: str = "scores"
    analytics_transaction_type: str = "PAYMENT"

    # ── LLM ─────────────────────────────────────────────────────
    llm_provider: Literal["deepseek", "anthropic", "openai_compatible"] = "deepseek"
    llm_model: str = "deepseek-chat"
    deepseek_api_key: str = "replace-me"
    anthropic_api_key: str | None = None
    openai_compatible_api_key: str | None = None
    openai_compatible_base_url: str | None = None

    # ── Limits ──────────────────────────────────────────────────
    rate_limit_per_min: int = 10
    max_tokens_per_turn: int = 1500
    statement_timeout_s: int = 5
    max_regen_attempts: int = 2
    history_max_turns: int = 10

    # ── Score provider ("mock" reads canned fixtures; used in tests) ──
    score_provider: Literal["db", "mock"] = "db"


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings_for_tests() -> None:
    """Reset the settings singleton AND drop any cached DB engine/sessionmaker.

    The DB engine/sessionmaker singletons in ``app.services.transactions``
    outlive a Settings change otherwise, so tests that flip ``database_url``
    would reuse a stale connection pool. Live-DB tests should still await
    ``dispose_engine()`` in their teardown to actually close the pool;
    this only clears the references so the next call rebuilds them.
    """
    global _settings
    _settings = None
    from app.services import transactions as _txn

    _txn._engine = None
    _txn._sessionmaker = None
