"""Guardrails layer: policy enforcement around model I/O — STRUCTURE ONLY.

Planned (ai.md §4: guardrails, PII redaction, prompt injection defenses):
- Input pass: PII redaction (typed placeholders), prompt-injection
  heuristics, denied-topic filtering — before any tokens are spent.
- Output pass: PII re-check, topic filter, and (later) a grounding check
  for hint/solution outputs — before the user sees anything.
- Guardrails are the app's policy boundary, independent of any prompt:
  a verdict is code-enforced, not requested from the model.

Integration point: `TutorFlow.chat_reply` runs the configured guardrails on
the latest user message before calling the gateway; a blocked verdict
returns a refusal without spending tokens. Which guardrails each task gets
is config (`TutorSettings.task_guardrails`), mirroring `task_tools` — the
registry below is the whitelist.
"""

from ai_tutor.guardrails.base import (
    Guardrail,
    GuardrailVerdict,
    PIIRedactor,
    PromptInjectionFilter,
)

GUARDRAIL_REGISTRY: dict[str, Guardrail] = {
    guardrail.name: guardrail for guardrail in (PIIRedactor(), PromptInjectionFilter())
}


def resolve_guardrails(names: list[str] | None) -> list[Guardrail]:
    """Map configured guardrail names to instances, ignoring unknown names."""
    if not names:
        return []
    return [GUARDRAIL_REGISTRY[name] for name in names if name in GUARDRAIL_REGISTRY]


__all__ = [
    "GUARDRAIL_REGISTRY",
    "Guardrail",
    "GuardrailVerdict",
    "PIIRedactor",
    "PromptInjectionFilter",
    "resolve_guardrails",
]
