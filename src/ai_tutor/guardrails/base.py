"""Guardrail contract and planned implementations — STRUCTURE ONLY."""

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


class PIIRedactor(Guardrail):
    """Replace PII with typed placeholders (`<STUDENT_NAME_1>`) before the
    text reaches a provider or a trace. Not implemented yet — currently a
    passthrough (allows everything unchanged) so it can be wired into the
    pipeline today. Planned backend: NER + pattern rules, measured recall
    on labeled samples."""

    name = "pii_redactor"

    async def check(self, text: str) -> GuardrailVerdict:
        # TODO(guardrails): detect + replace PII, return transformed text.
        return GuardrailVerdict(allowed=True, text=text)


class PromptInjectionFilter(Guardrail):
    """Flag input that tries to override system instructions. Not
    implemented yet — currently a passthrough (allows everything). Planned:
    heuristics + classifier, fail-safe to blocked for high-confidence hits,
    regression suite of injection cases."""

    name = "prompt_injection_filter"

    async def check(self, text: str) -> GuardrailVerdict:
        # TODO(guardrails): score for injection, block above threshold.
        return GuardrailVerdict(allowed=True, text=text)
