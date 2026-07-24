"""Output guardrails — run after the LLM produces its answer.

Rules enforced (cheap, deterministic, regex + token match):
  R2 — no numeric outcome guarantees (regex rejects phrases like
       "score will rise by 12 points").
  R3 — the disclaimer is present (code-injected; the LLM cannot drop it).
  R4 — recommendations never target ``is_actionable=False`` features
       (matched by their friendly_name in an advisory sentence).

R1 (every advisory sentence must reference a tool-returned feature) was
removed: the LLM naturally rephrases feature names in Indonesian, and
exact substring matching rejected valid answers. R4 remains per-sentence
strict — that is the safety-critical guardrail.

On fail we regenerate with a tightened prompt (max ``max_regen_attempts``
retries). If still failing we fall back to a templated safe answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.models.schemas import Intent, ToolResult
from app.services.prompts import DISCLAIMER

# Phrases the LLM must never emit (numeric score guarantees).
_NUMERIC_GUARANTEE_RE = re.compile(
    r"(skor|score).{0,40}(akan\s+)?(naik|turun|naik\s+sebesar|naik\s+\d+|increase\s+by|"
    r"rise\s+by|go\s+up\s+by|fall\s+by|drop\s+by)\s*\d+",
    re.IGNORECASE,
)

# Sentence-level split that keeps both Latin and Bahasa punctuation.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+")

# Markdown modifiers that must be stripped (the frontend renders plain text).
# Order matters: strip ** before *, and __ before single _ (left intact).
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", re.DOTALL)
_MD_UNDERLINE_RE = re.compile(r"__(.+?)__", re.DOTALL)
_MD_CODE_RE = re.compile(r"`(.+?)`", re.DOTALL)
_MD_HEADER_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_MD_NUMBER_RE = re.compile(r"^\s*\d+\.\s+", re.MULTILINE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_QUOTE_RE = re.compile(r"^>\s?", re.MULTILINE)


def strip_markdown(text: str) -> str:
    """Remove markdown formatting so answers render cleanly as plain text.

    Idempotent. Runs after the LLM produces its answer, before the disclaimer
    is injected. Single underscores inside words (e.g. total_income_proxy) are
    preserved — only ``__underline__`` is stripped.
    """
    text = _MD_BOLD_RE.sub(r"\1", text)
    text = _MD_UNDERLINE_RE.sub(r"\1", text)
    text = _MD_ITALIC_RE.sub(r"\1", text)
    text = _MD_CODE_RE.sub(r"\1", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_HEADER_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_NUMBER_RE.sub("", text)
    text = _MD_QUOTE_RE.sub("", text)
    return text


@dataclass
class GuardrailResult:
    ok: bool
    reason: str | None = None


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def _is_advisory(sentence: str) -> bool:
    """Heuristic: does this sentence give advice or imply causation?"""
    markers = [
        "sebaiknya", "cobalah", "coba", "andalkan", "dorong", "tingkatkan", "naikkan",
        "kurangi", "hindari", "perbanyak", "segera", "should", "try to", "consider",
        "aim to", "avoid", "increase", "reduce", "may help", "tends to",
    ]
    low = sentence.lower()
    return any(m in low for m in markers)


def validate(
    intent: Intent,
    answer: str,
    tool_results: list[ToolResult],
) -> GuardrailResult:
    # Off-topic answers are template-only; just ensure the off-topic template
    # marker is present (cheap sanity) — they bypass other checks.
    if intent == "off_topic":
        if "di luar cakupan" in answer:
            return GuardrailResult(ok=True)
        return GuardrailResult(ok=False, reason="off_topic answer missing template marker")

    # General smalltalk answers are template-only (no disclaimer expected);
    # ensure the greeting/help marker is present — they bypass other checks.
    if intent == "general":
        if any(m in answer for m in ("Halo", "bisa membantu", "ingin Anda tanyakan")):
            return GuardrailResult(ok=True)
        return GuardrailResult(ok=False, reason="general answer missing template marker")

    # R3 — disclaimer must be present (it is code-injected; absence means
    # the LLM stripped it, which we refuse to ship).
    if DISCLAIMER not in answer:
        return GuardrailResult(ok=False, reason="disclaimer missing")

    # R2 — no numeric guarantees.
    if _NUMERIC_GUARANTEE_RE.search(answer):
        return GuardrailResult(ok=False, reason="numeric score guarantee detected")

    if not tool_results:
        return GuardrailResult(ok=True)

    # Collect non-actionable feature labels for R4.
    non_actionable_friendly: set[str] = set()
    from app.models.schemas import ScoreExplanationResult

    for tr in tool_results:
        if isinstance(tr, ScoreExplanationResult):
            for c in list(tr.top_helping) + list(tr.top_hurting):
                if not c.is_actionable:
                    non_actionable_friendly.add(c.friendly_name.lower())

    # R4 — advisory sentences must not target non-actionable features.
    for sentence in _sentences(answer):
        if not _is_advisory(sentence):
            continue
        sent_low = sentence.lower()
        if any(nf in sent_low for nf in non_actionable_friendly):
            return GuardrailResult(
                ok=False, reason=f"advisory sentence references non-actionable feature: {sentence!r}"
            )
    return GuardrailResult(ok=True)


def inject_disclaimer(answer: str) -> str:
    """Code-controlled disclaimer appended after every (non-off-topic) answer."""
    if DISCLAIMER in answer:
        return answer
    return f"{answer.rstrip()}\n\n{DISCLAIMER}"