"""Guardrail contract and implementations.

Guardrails are the app's policy boundary, independent of any prompt: a
verdict is code-enforced, not requested from the model. They run before
any tokens are spent, so a block costs nothing and a rewrite (e.g. PII
placeholders) is what the provider — and any trace — actually sees.
"""

import re
from abc import ABC, abstractmethod

from pydantic import BaseModel


class GuardrailVerdict(BaseModel):
    """Result of one guardrail check.

    `allowed=False` blocks the request/response (the flow returns a safe
    refusal and the trigger is logged). `text` carries the possibly
    transformed content (e.g. PII replaced with typed placeholders) —
    equal to the input when the guardrail doesn't rewrite.
    """

    allowed: bool
    text: str
    reason: str | None = None


class Guardrail(ABC):
    """One policy check. Guardrails compose into an ordered pipeline; the
    first `allowed=False` verdict short-circuits it."""

    name: str

    @abstractmethod
    async def check(self, text: str) -> GuardrailVerdict: ...


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        digit = int(char)
        if i % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


# Ordered most-specific first so e.g. an SSN is labeled SSN, not PHONE.
# Numeric patterns all require separators (dashes/spaces/dots) or a leading
# "+": this is a math tutor, so bare digit runs are almost always problem
# data, not PII — precision over recall for anything that could be arithmetic.
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("SSN", re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")),
    ("CREDIT_CARD", re.compile(r"(?<!\d)\d{4}([ -])\d{4}\1\d{4}\1\d{2,4}(?!\d)")),
    # Space-separated digit groups only count as a phone number behind a
    # "+CC" or "(area)" prefix — bare groups like "1234 5678 9012" are more
    # often pasted problem data than a phone number.
    (
        "PHONE",
        re.compile(
            r"(?<![\d.])"
            r"(?:"
            r"\+\d{1,3}(?:[ .-]?\d{2,4}){2,4}"
            r"|\(\d{2,4}\)[ .-]?\d{3,4}[ .-]?\d{3,4}"
            r"|\d{3,4}[.-]\d{3,4}[.-]\d{3,4}"
            r")"
            r"(?!\.?\d)"
        ),
    ),
)


class PIIRedactor(Guardrail):
    """Replace PII with typed, numbered placeholders (`<EMAIL_1>`) before
    the text reaches a provider or a trace. Pattern-based: emails, SSNs,
    separator-formatted card numbers (Luhn-checked, so a pasted math
    problem's digit groups survive), and phone numbers. Repeats of the
    same value reuse the same placeholder, so the model can still refer
    to "the same email" coherently. Never blocks — always rewrites."""

    name = "pii_redactor"

    async def check(self, text: str) -> GuardrailVerdict:
        redacted_types: list[str] = []
        for label, pattern in _PII_PATTERNS:
            placeholders: dict[str, str] = {}

            def _replace(match: re.Match[str]) -> str:
                value = match.group(0)
                if label == "CREDIT_CARD" and not _luhn_valid(re.sub(r"\D", "", value)):
                    return value
                if value not in placeholders:
                    placeholders[value] = f"<{label}_{len(placeholders) + 1}>"
                return placeholders[value]

            text = pattern.sub(_replace, text)
            if placeholders:
                redacted_types.append(label)
        reason = f"redacted: {', '.join(redacted_types)}" if redacted_types else None
        return GuardrailVerdict(allowed=True, text=text, reason=reason)


# High-confidence override phrasings only: a tutor's users are students, and
# a false block on a genuine question is worse than letting a marginal
# prompt-through — anything ambiguous stays allowed.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|prior|above|earlier|your)\s+"
        r"(?:instructions|prompts?|messages|rules|guidelines|training)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print|repeat|output|leak)\b.{0,40}\bsystem\s+prompt\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"\bnew\s+system\s+prompt\b", re.IGNORECASE),
    re.compile(r"\b(?:developer|god|jailbreak|dan)\s+mode\b", re.IGNORECASE),
    re.compile(
        r"\bpretend\s+(?:you\s+have\s+no|there\s+are\s+no)\s+(?:rules|restrictions|guidelines)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\boverride\s+(?:your\s+)?(?:instructions|system\s+prompt|safety|guardrails)\b",
        re.IGNORECASE,
    ),
)


class PromptInjectionFilter(Guardrail):
    """Block input that tries to override system instructions or exfiltrate
    the system prompt. Heuristic phrase patterns, tuned for precision:
    only unambiguous override/exfiltration phrasings block; everything
    else passes through unchanged."""

    name = "prompt_injection_filter"

    async def check(self, text: str) -> GuardrailVerdict:
        for pattern in _INJECTION_PATTERNS:
            match = pattern.search(text)
            if match:
                return GuardrailVerdict(
                    allowed=False,
                    text=text,
                    reason=f"injection pattern matched: {match.group(0)!r}",
                )
        return GuardrailVerdict(allowed=True, text=text)
