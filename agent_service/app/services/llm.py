"""LLM provider factory.

All orchestration code talks to ``BaseChatModel``; switching providers
(deepseek, anthropic, openai_compatible) = flipping env vars. This keeps
the reliability A/B between providers free of code changes elsewhere.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import SecretStr

from app.core.config import Settings

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

# A chat model instance owns an outbound HTTP connection pool; building one
# per request leaks sockets under load. Cache exactly one instance per
# (provider, model) pair — keyed WITHOUT the secret so we never log it.
_LLM_LOCK_KEYS: dict[tuple[str, str], "BaseChatModel"] = {}


def make_llm(settings: Settings) -> "BaseChatModel":
    if settings.llm_provider == "deepseek":
        try:
            from langchain_deepseek import ChatDeepSeek
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "langchain-deepseek not installed; add it to requirements.txt"
            ) from exc
        return ChatDeepSeek(  # pyright: ignore[reportCallIssue]
            model=settings.llm_model,
            temperature=0.2,
            max_tokens=settings.max_tokens_per_turn,
        )

    if settings.llm_provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "langchain-anthropic not installed; add it to requirements.txt"
            ) from exc
        return ChatAnthropic(  # pyright: ignore[reportCallIssue]
            model_name=settings.llm_model or "claude-3-5-sonnet-latest",
            temperature=0.2,
            max_tokens=settings.max_tokens_per_turn,  # pyright: ignore[reportCallIssue]
        )

    if settings.llm_provider == "openai_compatible":
        # OpenAI-compatible endpoints include OpenCode Zen, Ollama, LM Studio,
        # Groq, etc. We set base_url to the target server's /v1 prefix.
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "langchain-openai not installed; add it to requirements.txt"
            ) from exc
        return ChatOpenAI(  # pyright: ignore[reportCallIssue]
            model=settings.llm_model,
            api_key=SecretStr(settings.openai_compatible_api_key or ""),
            base_url=settings.openai_compatible_base_url,
            temperature=0.2,
            max_tokens=settings.max_tokens_per_turn,  # pyright: ignore[reportCallIssue]
        )

    raise ValueError(f"Unknown llm_provider: {settings.llm_provider!r}")


def get_llm(settings: Settings) -> "BaseChatModel":
    """Process-wide cached LLM client.

    Returns the singleton for the active provider+model, building it on first
    use. Use this in the request path (``make_llm`` stays raw for tests).
    """
    key = (settings.llm_provider, settings.llm_model)
    cached = _LLM_LOCK_KEYS.get(key)
    if cached is not None:
        return cached
    client = make_llm(settings)
    _LLM_LOCK_KEYS[key] = client
    return client


def reset_llm_cache() -> None:
    """Drop cached clients (tests that flip provider/model should call this)."""
    _LLM_LOCK_KEYS.clear()