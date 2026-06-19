"""Provider-agnostic LLM construction.

build_llm() returns a chat model for whichever provider the environment selects.
The rest of the codebase (graph.py) depends only on the LangChain BaseChatModel
interface — `.bind_tools(...)` and `.invoke(...)` — so swapping Groq for Gemini
for the offline stub changes ONE function, not the agent.

WHY lazy imports: we import a provider's SDK only inside its branch. That way a
anyone running stub mode never needs `langchain-groq` installed, and a Groq
user never needs the Gemini package. It also gives a friendly error if the
chosen provider's package or key is missing, instead of an import crash at
startup.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from .config import Settings, get_settings
from .stub_llm import build_stub_llm


def build_llm(settings: Settings | None = None) -> BaseChatModel:
    """Build the chat model for the configured provider.

    Args:
        settings: Optional pre-loaded settings (tests pass their own). Defaults
            to reading the current environment.

    Returns:
        A LangChain chat model. Call `.bind_tools(TOOLS)` on it to get the
        tool-aware model the agent node uses.
    """
    settings = settings or get_settings()

    if settings.provider == "stub":
        # No key, no network for the LLM. The deterministic fake model.
        return build_stub_llm()

    if settings.provider == "groq":
        if not settings.groq_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=groq but GROQ_API_KEY is not set. Add it to .env, "
                "or run with --stub for a keyless demo."
            )
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(
                "langchain-groq is not installed. Run: pip install langchain-groq"
            ) from exc
        # temperature=0 -> as deterministic as the provider allows. For a tool
        # router we want consistent decisions, not creative variance.
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )

    if settings.provider == "gemini":
        if not settings.google_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=gemini but GOOGLE_API_KEY is not set. Add it to "
                ".env, or run with --stub for a keyless demo."
            )
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:  # pragma: no cover - environment-specific
            raise RuntimeError(
                "langchain-google-genai is not installed. "
                "Run: pip install langchain-google-genai"
            ) from exc
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0,
        )

    # get_settings() already validates the provider, so this is defence in depth.
    raise ValueError(f"Unhandled provider: {settings.provider!r}")
