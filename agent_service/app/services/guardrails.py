"""Output guardrails — run after the LLM produces its answer.

Rules enforced (cheap, deterministic, regex + token match):
  R1 — every recommendation sentence references a feature name returned
       by a tool (substring match against ``friendly_name`` or ``feature``).
  R2 — no numeric outcome guarantees (regex rejects phrases like
       "score will rise by 12 points").
  R3 — the disclaimer is present (code-injected; the LLM cannot drop it).
  R4 — recommendations never target ``is_actionable=False`` features
       (matched by their friendly_name in an advisory sentence).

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

    # R3 — disclaimer must be present (it is code-injected; absence means
    # the LLM stripped it, which we refuse to ship).
    if DISCLAIMER not in answer:
        return GuardrailResult(ok=False, reason="disclaimer missing")

    # R2 — no numeric guarantees.
    if _NUMERIC_GUARANTEE_RE.search(answer):
        return GuardrailResult(ok=False, reason="numeric score guarantee detected")

    if not tool_results:
        return GuardrailResult(ok=True)

    # Collect the universe of feature labels the LLM may discuss.
    allowed_features: set[str] = set()
    actionable_features: set[str] = set()
    non_actionable_friendly: set[str] = set()
    from app.models.schemas import ScoreExplanationResult

    for tr in tool_results:
        if isinstance(tr, ScoreExplanationResult):
            for c in list(tr.top_helping) + list(tr.top_hurting):
                allowed_features.add(c.feature.lower())
                allowed_features.add(c.friendly_name.lower())
                if c.is_actionable:
                    actionable_features.add(c.friendly_name.lower())
                else:
                    non_actionable_friendly.add(c.friendly_name.lower())

    # R1 + R4 — advisory sentences must reference an allowed feature, and
    # not reference a non-actionable one as if it were controllable.
    for sentence in _sentences(answer):
        if not _is_advisory(sentence):
            continue
        sent_low = sentence.lower()
        # R4: advisory sentence about a non-actionable feature -> reject.
        if any(nf in sent_low for nf in non_actionable_friendly):
            return GuardrailResult(
                ok=False, reason=f"advisory sentence references non-actionable feature: {sentence!r}"
            )
        # R1: advisory sentence must reference at least one allowed feature.
        if allowed_features and not any(af in sent_low for af in allowed_features):
            return GuardrailResult(
                ok=False, reason=f"advisory sentence references no tool-returned feature: {sentence!r}"
            )
    return GuardrailResult(ok=True)


def inject_disclaimer(answer: str) -> str:
    """Code-controlled disclaimer appended after every (non-off-topic) answer."""
    if DISCLAIMER in answer:
        return answer
    return f"{answer.rstrip()}\n\n{DISCLAIMER}"