"""Filters a model chain down to the candidates one call is actually allowed
to use — credentials configured, (when required) tool/vision support, and
(when a prompt size is given) a large enough context window."""

from typing import Sequence

from ai_gateway.client_factory import has_credentials
from ai_gateway.errors import GatewayError
from ai_gateway.models import MODEL_CAPABILITIES, MODEL_CONTEXT_WINDOW, Model, ModelCapability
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


def fits_context_window(model_id: str, prompt_tokens: int, reserved_output_tokens: int) -> bool:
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
    return prompt_tokens + reserved_output_tokens <= window


def candidate_models(
    settings: Settings,
    model_chain: Sequence[str] | None,
    *,
    require_tools: bool = False,
    require_vision: bool = False,
    prompt_tokens: int | None = None,
    reserved_output_tokens: int = 0,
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
            m for m in available if fits_context_window(m, prompt_tokens, reserved_output_tokens)
        ]
        if not fitting:
            raise GatewayError(
                f"No model in chain {chain} has a large enough context window for an "
                f"estimated {prompt_tokens}-token prompt"
            )
        available = fitting
    return available
