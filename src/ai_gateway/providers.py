"""Supported LLM providers.

Model IDs are "<provider>:<model>" strings passed straight to LangChain's
`init_chat_model`. This enum is the single source of truth for the provider
prefix — used to build default model chains, look up API-key settings, and
branch on provider-specific behavior (e.g. Ollama's base_url) — so a raw
provider string never has to be typed twice.
"""

from enum import Enum

from ai_gateway.models import Model


class Provider(str, Enum):
    OPENAI = "openai"
    OPENROUTER = "openrouter"
    ANTHROPIC = "anthropic"
    GOOGLE_GENAI = "google_genai"
    OLLAMA = "ollama"
    ALIBABA = "alibaba"
    ANYAPI = "anyapi"
    GROQ = "groq"
    GITHUB = "github"
    HYPERBOLIC = "hyperbolic"
    # A distinct identity from OLLAMA even though both ride `langchain-ollama`
    # — this one is dedicated to ai_gateway.embeddings.embed_text and, unlike
    # OLLAMA (Ollama Cloud by default, used for chat), defaults to a local
    # native server (`just ollama-up`). Kept separate because the two need
    # independent base_url/api_key settings: an Ollama Cloud key observed
    # authorized for /api/chat can still 401 on /api/embed, so chat and
    # embeddings can't safely share one connection config.
    OLLAMA_EMBED = "ollama_embed"

    def model_id(self, model: Model) -> str:
        return f"{self.value}:{model}"
