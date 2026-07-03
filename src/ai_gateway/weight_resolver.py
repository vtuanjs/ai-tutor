"""Dynamic task-weight resolution.

A task's static weight (e.g. ai_tutor.settings.TutorSettings.task_weights) is
a floor, not a ceiling —
a large enough input escalates it one tier so it lands on a stronger model,
even though the task is normally light.
"""

from ai_gateway.model_tier import ModelTier

_TIER_ORDER = [ModelTier.LIGHT, ModelTier.STANDARD, ModelTier.HEAVY]


def escalate_for_input_size(
    base_tier: ModelTier, input_chars: int, threshold_chars: int
) -> ModelTier:
    if input_chars < threshold_chars:
        return base_tier
    next_index = min(_TIER_ORDER.index(base_tier) + 1, len(_TIER_ORDER) - 1)
    return _TIER_ORDER[next_index]
