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


def max_completion_tokens(model_id: str) -> int | None:
    """`model_id`'s published max output tokens (`MODEL_MAX_COMPLETION_TOKENS`),
    or None if unrecognized/undeclared — meaning unbounded as far as this
    module is concerned."""
    _, model = parse_model_id(model_id)
    try:
        model_enum = Model(model)
    except ValueError:
        return None
    return MODEL_MAX_COMPLETION_TOKENS.get(model_enum)


def clamp_max_tokens(model_id: str, max_tokens: int | None) -> int | None:
    """Caller's `max_tokens` clamped to `model_id`'s own completion ceiling.
    A fallback chain can mix models with very different ceilings behind one
    `max_tokens` value, so each attempt clamps independently rather than
    erroring at the provider. `None` (no cap requested) passes through
    unchanged — clamping only kicks in when a cap was actually asked for."""
    if max_tokens is None:
        return None
    ceiling = max_completion_tokens(model_id)
    return max_tokens if ceiling is None else min(max_tokens, ceiling)


def fits_context_window(model_id: str, prompt_tokens: int, max_tokens: int | None) -> bool:
    """Estimates whether `model_id`'s context window fits `prompt_tokens`
    plus the tokens it may generate. `max_tokens` unset means the caller left
    output uncapped, so the model's own published completion ceiling
    (`MODEL_MAX_COMPLETION_TOKENS`) is used as a conservative reserve instead
    — the same ceiling `clamp_max_tokens` would apply if a cap were given."""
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
    ceiling = MODEL_MAX_COMPLETION_TOKENS.get(model_enum)
    reserved = clamp_max_tokens(model_id, max_tokens) if max_tokens is not None else ceiling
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
        fitting = [m for m in available if fits_context_window(m, prompt_tokens, max_tokens)]
        if not fitting:
            raise GatewayError(
                f"No model in chain {chain} has a large enough context window for an "
                f"estimated {prompt_tokens}-token prompt"
            )
        available = fitting
    return available
