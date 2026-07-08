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
    CEREBRAS = "cerebras"
    SAMBANOVA = "sambanova"
    # Embeddings run in-process via sentence-transformers (langchain-huggingface),
    # dedicated to ai_gateway.embeddings.embed_text — no external server or API
    # key, unlike every chat provider above. The model weights download from the
    # HuggingFace Hub on first use, then run locally on CPU/GPU.
    HUGGINGFACE_EMBED = "huggingface_embed"

    def model_id(self, model: Model) -> str:
        return f"{self.value}:{model}"
