"""Filters a model chain down to the candidates one call is actually allowed
to use — credentials configured, and (when required) tool/vision support."""

from typing import Sequence

from ai_gateway.client_factory import has_credentials
from ai_gateway.errors import GatewayError
from ai_gateway.models import TOOL_INCAPABLE_MODELS, VISION_CAPABLE_MODELS, Model
from ai_gateway.settings import Settings
from pkg.utils import parse_model_id


def supports_tools(model_id: str) -> bool:
    _, model = parse_model_id(model_id)
    try:
        model_enum = Model(model)
    except ValueError:
        # Unrecognized model: assume tool-capable, let the call fail naturally if not.
        return True
    return model_enum not in TOOL_INCAPABLE_MODELS


def supports_vision(model_id: str) -> bool:
    _, model = parse_model_id(model_id)
    try:
        model_enum = Model(model)
    except ValueError:
        # Unrecognized model: assume vision-incapable — unlike tool-calling,
        # most configured models can't see images, so this is an allowlist.
        return False
    return model_enum in VISION_CAPABLE_MODELS


def candidate_models(
    settings: Settings,
    model_chain: Sequence[str] | None,
    *,
    require_tools: bool = False,
    require_vision: bool = False,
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
    return available
