"""Supported model names, one per provider in the default chain.

Kept separate from Provider so a model id is always composed as
`Provider.X.model_id(Model.Y)` — no raw model-name string typed into
settings or call sites.
"""

from enum import Enum


class Model(str, Enum):
    # OpenRouter vendor slugs (see Settings.openai_base_url). For OpenAI's own
    # endpoint these would be the bare names "gpt-4o-mini" / "gpt-4o".
    GPT_4O_MINI = "openai/gpt-4o-mini"
    GPT_4O = "openai/gpt-4o"
    CLAUDE_HAIKU_4_5 = "claude-haiku-4-5"
    CLAUDE_SONNET_4_5 = "claude-sonnet-4-5"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"
    GEMINI_2_5_PRO = "gemini-2.5-pro"
    GEMINI_2_5_FLASH_LITE = "google/gemini-2.5-flash-lite"
    QWEN3_4B = "qwen3:4b"
    QWEN_TURBO = "qwen-turbo"
    QWEN_PLUS = "qwen-plus"
    QWEN_MAX = "qwen-max"

    # AnyAPI (https://anyapi.ai) vendor slugs — an OpenAI-wire-format
    # aggregator (see Provider.ANYAPI), used to fill the Anthropic/Google
    # slots in the fallback chains with one key when native ANTHROPIC_API_KEY/
    # GOOGLE_API_KEY aren't configured.
    ANYAPI_CLAUDE_HAIKU_4_5 = "anthropic/claude-haiku-4.5"
    ANYAPI_CLAUDE_SONNET_5 = "anthropic/claude-sonnet-5"
    ANYAPI_GEMINI_2_5_FLASH = "google/gemini-2.5-flash"
    ANYAPI_GEMINI_2_5_PRO = "google/gemini-2.5-pro"
    # Free-tier vision-capable model on AnyAPI — the last-resort vision
    # fallback, since Ollama's qwen3:4b (the free last-resort for everything
    # else) is text-only.
    ANYAPI_GEMMA_4_26B_FREE = "google/gemma-4-26b-a4b-it:free"

    def __str__(self) -> str:
        return self.value


# Models known not to support tool/function calling reliably (e.g. tiny local
# models). Everything else is assumed tool-capable, including models not yet
# in this enum — see model_selection.supports_tools.
TOOL_INCAPABLE_MODELS: frozenset[Model] = frozenset()

# Models known to accept image content in a chat message — an allowlist,
# opposite polarity from TOOL_INCAPABLE_MODELS above. Tool-calling is broadly
# supported so "assume capable, list exceptions" is safe; vision is the
# exception among today's configured models (Ollama's qwen3:4b and Alibaba's
# qwen-turbo/plus/max are text-only chat models — only their separate
# unlisted "-vl-" variants see images), so "assume incapable, list
# exceptions" is the safe default — see model_selection.supports_vision.
VISION_CAPABLE_MODELS: frozenset[Model] = frozenset(
    {
        Model.GPT_4O_MINI,
        Model.GPT_4O,
        Model.CLAUDE_HAIKU_4_5,
        Model.CLAUDE_SONNET_4_5,
        Model.GEMINI_2_5_FLASH,
        Model.GEMINI_2_5_PRO,
        Model.GEMINI_2_5_FLASH_LITE,
        Model.ANYAPI_CLAUDE_HAIKU_4_5,
        Model.ANYAPI_CLAUDE_SONNET_5,
        Model.ANYAPI_GEMINI_2_5_FLASH,
        Model.ANYAPI_GEMINI_2_5_PRO,
        Model.ANYAPI_GEMMA_4_26B_FREE,
    }
)
