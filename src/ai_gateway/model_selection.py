"""Filters a model chain down to the candidates one call is actually allowed
to use — credentials configured, (when required) tool/vision support, and
(when a prompt size is given) a large enough context window."""

from typing import Sequence

from ai_gateway.client_factory import has_credentials
from ai_gateway.errors import GatewayError
from ai_gateway.models import (
    MODEL_CAPABILITIES,
    MODEL_CONTEXT_WINDOW,
    MODEL_MAX_COMPLETION_TOKENS,
    Model,
    ModelCapability,
)
from ai_gateway.settings import Settings
from pkg.utils import parse_model_id


def supports_tools(model_id: str) -> bool:
    _, model = parse_model_id(model_id)
    try:
        model_enum = Model(model)
    except ValueError:
        # Unrecognized model: assume tool-capable, let the call fail naturally if not.
        return True
    capabilities = MODEL_CAPABILITIES.get(model_enum)
    return capabilities is None or ModelCapability.TOOLS in capabilities


def supports_vision(model_id: str) -> bool:
    _, model = parse_model_id(model_id)
    try:
        model_enum = Model(model)
    except ValueError:
        # Unrecognized model: assume vision-incapable — unlike tool-calling,
        # most configured models can't see images, so this is the exception
        # that must be declared rather than assumed.
        return False
    capabilities = MODEL_CAPABILITIES.get(model_enum)
    return capabilities is not None and ModelCapability.VISION in capabilities


def max_completion_tokens(model_id: str, settings: Settings) -> int | None:
    """`model_id`'s output-token ceiling: `settings.model_max_tokens_overrides`
    (keyed by the full "<provider>:<model>" id) takes precedence over the
    shared `MODEL_MAX_COMPLETION_TOKENS` (keyed by `Model` alone), since two
    chain entries can share a `Model` enum value across providers — e.g.
    `Provider.OPENROUTER`'s account affording a lower ceiling than the same
    `Model.GPT_4O` served natively by `Provider.OPENAI` — without one route's
    limit leaking onto the other's. None if unrecognized/undeclared — meaning
    unbounded as far as this module is concerned."""
    if model_id in settings.model_max_tokens_overrides:
        return settings.model_max_tokens_overrides[model_id]
    _, model = parse_model_id(model_id)
    try:
        model_enum = Model(model)
    except ValueError:
        return None
    return MODEL_MAX_COMPLETION_TOKENS.get(model_enum)


def clamp_max_tokens(model_id: str, max_tokens: int | None, settings: Settings) -> int | None:
    """Caller's `max_tokens` clamped to `model_id`'s own completion ceiling.
    A fallback chain can mix models with very different ceilings behind one
    `max_tokens` value, so each attempt clamps independently rather than
    erroring at the provider. `None` (no cap requested) passes through
    unchanged and clamping is skipped — *except* a `model_max_tokens_overrides`
    entry, which is a hard per-route cap (e.g. a proxy account that can't
    afford the model's real ceiling) and applies whether or not the caller
    asked for one, since leaving `max_tokens` unset would otherwise let the
    provider default to the model's full (unaffordable) ceiling."""
    override = settings.model_max_tokens_overrides.get(model_id)
    if max_tokens is None:
        return override
    ceiling = max_completion_tokens(model_id, settings)
    return max_tokens if ceiling is None else min(max_tokens, ceiling)


def fits_context_window(
    model_id: str, prompt_tokens: int, max_tokens: int | None, settings: Settings
) -> bool:
    """Estimates whether `model_id`'s context window fits `prompt_tokens`
    plus the tokens it may generate. `max_tokens` unset means the caller left
    output uncapped, so the model's own completion ceiling
    (`max_completion_tokens`, override-aware) is used as a conservative
    reserve instead — the same ceiling `clamp_max_tokens` would apply if a cap
    were given."""
    _, model = parse_model_id(model_id)
    try:
        model_enum = Model(model)
    except ValueError:
        # Unrecognized model: assume it fits, same "assume capable" default
        # as supports_tools — let the call fail naturally if it doesn't.
        return True
    window = MODEL_CONTEXT_WINDOW.get(model_enum)
    if window is None:
        return True
    ceiling = max_completion_tokens(model_id, settings)
    reserved = (
        clamp_max_tokens(model_id, max_tokens, settings) if max_tokens is not None else ceiling
    )
    return prompt_tokens + (reserved or 0) <= window


def candidate_models(
    settings: Settings,
    model_chain: Sequence[str] | None,
    *,
    require_tools: bool = False,
    require_vision: bool = False,
    prompt_tokens: int | None = None,
    max_tokens: int | None = None,
) -> list[str]:
    chain = list(model_chain or settings.default_model_chain)
    available = [m for m in chain if has_credentials(settings, parse_model_id(m)[0])]
    if not available:
        raise GatewayError(f"No model in chain {chain} has credentials configured; check .env")
    if require_tools:
        available = [m for m in available if supports_tools(m)]
        if not available:
            raise GatewayError(f"No model in chain {chain} supports tool-calling")
    if require_vision:
        available = [m for m in available if supports_vision(m)]
        if not available:
            raise GatewayError(f"No model in chain {chain} supports image input")
    if prompt_tokens is not None:
        fitting = [
            m for m in available if fits_context_window(m, prompt_tokens, max_tokens, settings)
        ]
        if not fitting:
            raise GatewayError(
                f"No model in chain {chain} has a large enough context window for an "
                f"estimated {prompt_tokens}-token prompt"
            )
        available = fitting
    return available
